function out=run_image_experiment(cohort,action,mode)
% Train or score frozen networks using the published patient partitions.
% Example: run_image_experiment('kermany','infer','full').
if nargin<1, cohort="octdl"; end
if nargin<2, action="infer"; end
if nargin<3, mode="quick"; end
setup_reproduction(); study_paths(true);
action=lower(string(action)); assert(ismember(action,["train","infer"]));
c=reproduction_config(cohort,mode); T=load_locked_cohort(c,true);
if c.mode=="quick", T=quickCohort(T,c); end
assert(~isempty(T(T.Split=="train",:)) && ~isempty(T(T.Split=="val",:)) && ~isempty(T(T.Split=="test",:)));
checkFunctions(action);
out=fullfile(c.outputRoot,action+"_"+c.mode+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out);
diary(fullfile(out,'run.log')); cleanup=onCleanup(@()diary('off'));
save(fullfile(out,'configuration.mat'),'c','-v7'); writetable(T,fullfile(out,'cohort.csv'));
environment=ver; release=version; save(fullfile(out,'environment.mat'),'environment','release');
status=struct('state',"running",'action',action,'cohort',c.cohort,'mode',c.mode, ...
    'fitsCompleted',0,'fitsPlanned',numel(c.models)*numel(c.seeds),'MATLAB',version);
writeStatus();
try
    E=T(T.Split=="test",:);
    if c.cohort=="octdl"
        old=octdlTable(E); [Paths,Q,oldLevels]=compress_test(old,c,out);
        Levels=table(levelNames(oldLevels),oldLevels.Codec,oldLevels.Setting,VariableNames={'Name','Codec','Setting'});
        Rate=convertRates(Q,height(E),height(Levels),Paths);
    else
        [Paths,Rate,Levels]=p1r_encode(c,E,out);
    end
    D=struct([]);
    for model=reshape(c.models,1,[])
        for seed=reshape(c.seeds,1,[])
            folder=fullfile(out,model+"_seed"+seed); mkdir(folder);
            if action=="train"
                if c.cohort=="octdl"
                    [net,info,inputSize]=octdlTrain(c,T,model,seed); targetIndex="";
                else
                    [net,info,inputSize,targetIndex]=p1r_train(c,T,model,seed,c.taskType);
                end
                classNames=c.classes; checkpoint=fullfile(folder,'model.mat');
                save(checkpoint,'net','info','inputSize','classNames','targetIndex','c','-v7.3');
            else
                checkpoint=checkpointFile(c,model,seed);
                Z=load(checkpoint,'net','inputSize','classNames','targetIndex');
                assert(isfield(Z,'net') && isfield(Z,'classNames'),'Checkpoint structure is incomplete.');
                assert(isequal(string(Z.classNames(:)),c.classes(:)),'Checkpoint output order differs from the recipe.');
                net=Z.net; inputSize=net.Layers(1).InputSize;
                if isfield(Z,'inputSize'), assert(isequal(inputSize,Z.inputSize)); end
                targetIndex=""; if isfield(Z,'targetIndex'), targetIndex=Z.targetIndex; end
            end
            if c.cohort=="octdl"
                x=octdlEvaluate(c,net,inputSize,T,model,seed,Paths,Rate,Levels,checkpoint,folder);
            else
                evaluationConfig=c;
                if action=="infer" && c.taskType=="multilabel"
                    [evaluationConfig.frozenThresholds,evaluationConfig.thresholdOrigin]= ...
                        load_frozen_thresholds(c,model,seed);
                end
                x=p1r_evaluate(evaluationConfig,net,inputSize,targetIndex,T,model,seed,Paths,Rate,Levels,checkpoint,folder);
            end
            if isempty(D), D=x(:); else, D=[D;x(:)]; end %#ok<AGROW>
            status.fitsCompleted=status.fitsCompleted+1; writeStatus(); clear net
        end
    end
    save(fullfile(out,'canonical_D.mat'),'D','-v7.3');
    status.state="complete"; writeStatus();
catch ME
    status.state="failed"; status.error=string(ME.message); writeStatus(); rethrow(ME)
end
fprintf('Image experiment complete: %s\n',out);
    function writeStatus()
        fid=fopen(fullfile(out,'status.json'),'w'); assert(fid>=0); cl=onCleanup(@()fclose(fid));
        fprintf(fid,'%s',jsonencode(status,PrettyPrint=true));
    end
end

function [net,info,inputSize]=octdlTrain(c,T,model,seed)
% Preserve the original OCTDL minibatch training path and class order.
rng(seed,'twister'); net=imagePretrainedNetwork(model,NumClasses=numel(c.classes));
inputSize=net.Layers(1).InputSize;
tr=make_datastore(octdlTable(T(T.Split=="train",:)),inputSize,c);
va=make_datastore(octdlTable(T(T.Split=="val",:)),inputSize,c);
options=trainingOptions('adam',MaxEpochs=c.epochs,MiniBatchSize=c.batchSize, ...
    InitialLearnRate=c.learningRate,Shuffle='every-epoch',ValidationData=va, ...
    ValidationFrequency=max(1,ceil(nnz(T.Split=="train")/c.batchSize)), ...
    OutputNetwork='best-validation',ExecutionEnvironment=c.environment, ...
    ResetInputNormalization=false,Verbose=true,Plots='none');
[net,info]=trainnet(tr,net,'crossentropy',options);
end

function D=octdlEvaluate(c,net,inputSize,T,model,seed,Paths,Rate,Levels,checkpoint,folder)
E=T(T.Split=="test",:); V=T(T.Split=="val",:); K=numel(c.classes);
valDS=make_datastore(octdlTable(V),inputSize,c);
valScores=minibatchpredict(net,valDS,MiniBatchSize=c.batchSize,ExecutionEnvironment=c.environment);
Thresholds=nan(1,K);
for k=1:K
    y=V.Truth==c.classes(k); if ~any(y)||all(y), continue; end
    J=zeros(size(c.thresholdGrid));
    for j=1:numel(J), p=valScores(:,k)>=c.thresholdGrid(j); J(j)=mean(p(y))-mean(p(~y)); end
    [~,j]=max(J); Thresholds(k)=c.thresholdGrid(j);
end
Scores=zeros(height(E),K,height(Levels),'single');
for l=1:height(Levels)
    X=octdlTable(E); X.File=Paths(:,l); ds=make_datastore(X,inputSize,c);
    S=minibatchpredict(net,ds,MiniBatchSize=c.batchSize,ExecutionEnvironment=c.environment);
    assert(isequal(size(S),[height(E),K]) && all(isfinite(S),'all'));
    assert(max(abs(sum(S,2)-1))<1e-3); Scores(:,:,l)=S;
end
Controls=octdlControls(net,inputSize,E,Scores(:,:,1),c,folder);
test=octdlTable(E); scores=Scores; levels=Levels; thresholds=Thresholds; truth=E.Truth;
ids=E.ImageID; patients=E.PatientID; clusterIDs=E.GroupID; pixelHashes=E.PixelHash;
save(fullfile(folder,'predictions.mat'),'scores','test','levels','thresholds','truth','ids', ...
    'patients','clusterIDs','pixelHashes','c','-v7.3');
save(fullfile(folder,'validation_thresholds.mat'),'V','valScores','Thresholds','-v7.3');
D=struct('Dataset',c.dataset,'Task',c.task,'Model',model,'Seed',seed, ...
    'ClassNames',c.classes,'Images',E,'Scores',double(Scores),'Levels',Levels,'Paths',Paths, ...
    'Rate',Rate,'CheckpointPath',string(checkpoint),'Thresholds',[], ...
    'TargetIndex',[],'TaskType',"multiclass",'InputSize',inputSize,'NetVariable',"net");
Execution=struct('CheckpointSHA256',p1r_hash(checkpoint),'Config',c, ...
    'ControlPassed',all(Controls.Passed),'Status',"OCTDL_original_minibatch_path");
save(fullfile(folder,'canonical_D.mat'),'D','-v7.3');
save(fullfile(folder,'full_scores.mat'),'E','Scores','Levels','Paths','Rate','Thresholds','Execution','-v7.3');
end

function C=octdlControls(net,inputSize,E,reference,c,folder)
% Compare repeated and lossless-container inference in the original batches.
native=octdlTable(E); lossless=native;
controlFolder=fullfile(folder,'lossless_controls'); mkdir(controlFolder);
for i=1:height(E)
    file=fullfile(controlFolder,compose('%06d.png',i));
    A=imread(E.Path(i)); imwrite(A,file,'png');
    assert(isequal(A,imread(file)),'Lossless control changed decoded pixels.');
    lossless.File(i)=file;
end
C=table; [~,r]=max(reference,[],2);
for kind=["repeat_original_order","lossless_png_original_order"]
    X=native; if kind=="lossless_png_original_order", X=lossless; end
    ds=make_datastore(X,inputSize,c);
    S=minibatchpredict(net,ds,MiniBatchSize=c.batchSize,ExecutionEnvironment=c.environment);
    [~,prediction]=max(S,[],2); delta=max(abs(double(S)-double(reference)),[],2);
    changes=double(prediction~=r); passed=delta<=c.scoreTolerance & changes==0;
    C=[C;table(E.ImageID,repmat(kind,height(E),1),delta,changes,passed, ...
        VariableNames={'ImageID','Control','MaxScoreDifference','LabelChanges','Passed'})]; %#ok<AGROW>
end
writetable(C,fullfile(folder,'inference_controls.csv'));
assert(all(C.Passed),'OCTDL inference control failed; inspect inference_controls.csv.');
end

function Q=octdlTable(T)
Q=table(T.Path,T.ImageID,T.PatientID,T.Truth,T.Split,T.GroupID,T.PixelHash, ...
    VariableNames={'File','ImageID','PatientID','Label','Split','LeakageGroupID','PixelSHA256'});
end

function names=levelNames(T)
names=repmat("Reference",height(T),1);
for j=2:height(T)
    if T.Codec(j)=="jpeg", names(j)="JPEG_Q"+T.Setting(j);
    else, names(j)="JP2_CR"+T.Setting(j); end
end
end

function Rate=convertRates(Q,n,L,Paths)
Rate=struct('Bytes',zeros(n,L),'BPP',zeros(n,L),'PSNR',zeros(n,L),'SSIM',zeros(n,L),'FileSHA256',strings(n,L));
for l=1:L
    z=Q.Level==l; assert(nnz(z)==n);
    Rate.Bytes(:,l)=Q.Bytes(z); Rate.BPP(:,l)=Q.BitsPerPixel(z);
    Rate.PSNR(:,l)=Q.PSNR(z); Rate.SSIM(:,l)=Q.SSIM(z);
    for i=1:n, Rate.FileSHA256(i,l)=p1r_hash(Paths(i,l)); end
end
end

function T=quickCohort(T,c)
keep=false(height(T),1);
for role=["train","val","test"]
    ix=find(T.Split==role);
    if c.taskType=="multilabel"
        count=3; if role=="train", count=6; end
        ids=sort(unique(T.PatientID(ix))); ids=ids(1:min(count,numel(ids)));
        for id=reshape(ids,1,[])
            rows=find(T.PatientID==id & T.Split==role); [~,order]=sort(T.ImageID(rows)); rows=rows(order);
            sample=unique(round(linspace(1,numel(rows),min(12,numel(rows))))); keep(rows(sample))=true;
        end
        for k=1:size(T.Truth,2)
            for label=[0 1]
                if any(keep & T.Split==role & T.Truth(:,k)==label), continue; end
                candidates=find(T.Split==role & T.Truth(:,k)==label);
                assert(~isempty(candidates),'No validation label contrast for %s.',c.classes(k));
                [~,order]=sort(T.ImageID(candidates)); keep(candidates(order(1)))=true;
            end
        end
    else
        cap=10; if role=="train", cap=20; end
        for label=reshape(c.classes,1,[])
            rows=ix(T.Truth(ix)==label); keep(rows(1:min(cap,numel(rows))))=true;
        end
    end
end
T=T(keep,:);
end

function file=checkpointFile(c,model,seed)
p=study_paths(true); assert(strlength(p.checkpoint_root)>0,'Set checkpoint_root for frozen inference.');
registry=fullfile(p.root,'config','checkpoints.csv');
assert(isfile(registry),'Missing checkpoint registry: %s',registry);
R=readtable(registry,TextType='string',VariableNamingRule='preserve');
assert(all(ismember({'Dataset','Model','Seed','RelativePath','SHA256'},R.Properties.VariableNames)));
seeds=R.Seed; if ~isnumeric(seeds), seeds=str2double(string(seeds)); end
hit=string(R.Dataset)==c.dataset & string(R.Model)==model & seeds==seed;
assert(nnz(hit)==1,'Checkpoint registry key is missing or ambiguous.');
file=fullfile(p.checkpoint_root,string(R.RelativePath(hit)));
assert(isfile(file),'Missing checkpoint: %s. Training is an explicit separate action.',file);
assert(strcmpi(p1r_hash(file),string(R.SHA256(hit))),'Checkpoint differs from the published fitted network.');
end

function checkFunctions(action)
names=["imageDatastore","augmentedImageDatastore","psnr","ssim","minibatchpredict"];
if action=="train", names=[names,"trainnet","imagePretrainedNetwork"]; end
for name=names, assert(exist(name,'file')~=0,'Missing MATLAB function/toolbox: %s',name); end
end
