function R=p1_analyze(c,D,out)
% Paired, conditional-on-fitted-model analysis. Seeds are repeated fits.
% Confidence intervals are pointwise percentile group-bootstrap intervals.
if ~isfolder(out), mkdir(out); end
B=double(c.bootstrap); alpha=double(c.alpha); assert(B>=20 && B==floor(B));
draws=struct('Dataset',{},'GroupIDs',{},'Counts',{},'Seed',{});
if isfield(c,'savedDrawsFile') && strlength(string(c.savedDrawsFile))>0
    saved=load(c.savedDrawsFile,'draws'); draws=saved.draws;
    for j=1:numel(draws)
        draws(j).Dataset=string(draws(j).Dataset); draws(j).GroupIDs=string(draws(j).GroupIDs(:));
        assert(size(draws(j).Counts,1)>=B,'Saved bootstrap draws are insufficient.');
        draws(j).Counts=draws(j).Counts(1:B,:);
    end
end
summary=table; truthTable=table; directions=table; directionCI=table; destination=table; paired=table; availability=table; warned=strings(0,1);
% Each accumulator stores identical-cohort draws for an architecture's seed mean.
acc=struct('Key',{},'Point',{},'Replicates',{},'Metadata',{},'Seeds',{});
dirAcc=acc;
for d=1:numel(D)
    x=D(d); I=x.Images; n=height(I); L=height(x.Levels); K=numel(x.ClassNames);
    [groups,~,gi]=unique(I.GroupID); G=numel(groups); found=0;
    for j=1:numel(draws)
        if draws(j).Dataset==x.Dataset && isequal(draws(j).GroupIDs,groups), found=j; break; end
    end
    if found==0
        assert(~isfield(c,'savedDrawsFile') || strlength(string(c.savedDrawsFile))==0, ...
            'Saved bootstrap group order does not match the cohort.');
        chars=double(char(x.Dataset)); drawSeed=mod(double(c.bootstrapSeed)+sum(chars.*(1:numel(chars))),2^32-1);
        stream=RandStream('mt19937ar','Seed',drawSeed); C=zeros(B,G,'uint16');
        for b=1:B, C(b,:)=uint16(accumarray(randi(stream,G,G,1),1,[G 1])'); end
        found=numel(draws)+1; draws(found)=struct('Dataset',x.Dataset,'GroupIDs',groups,'Counts',C,'Seed',drawSeed);
    end
    C=double(draws(found).Counts); W=C(:,gi); P=p1_predict_indices(x); ref=P(:,1);
    [ok,y]=ismember(I.Truth,x.ClassNames); assert(all(ok));
    rare=20; if isfield(c,'rareGroupWarning'), rare=c.rareGroupWarning; end
    for k=1:K
        ng=numel(unique(I.GroupID(y==k))); warningKey=x.Dataset+"|"+x.Task+"|"+x.ClassNames(k);
        if ng<rare && ~ismember(warningKey,warned)
            warning('Paper1:SparseGroups','%s %s truth %s has %d independent groups; sparse/zero-event intervals are descriptive.',x.Dataset,x.Task,x.ClassNames(k),ng);
            warned(end+1)=warningKey; %#ok<AGROW>
        end
    end
    weights={ones(n,1)}; analyses="image_weighted";
    [~,~,pi]=unique(I.PatientID); patientN=accumarray(pi,1); weights{end+1}=1./patientN(pi); analyses(end+1)="equal_patient"; %#ok<AGROW>
    if all(strlength(I.PixelHash)>0)
        [~,keep]=unique(I.PixelHash,'stable'); u=zeros(n,1); u(keep)=1;
        weights{end+1}=u; analyses(end+1)="unique_pixel"; %#ok<AGROW>
        [~,~,hashIndex]=unique(I.PixelHash); conflicts=0;
        for h=1:max(hashIndex)
            if numel(unique(I.Truth(hashIndex==h)))>1, conflicts=conflicts+1; end
        end
        if conflicts>0
            warning('Paper1:DuplicateLabelConflict','%s %s has %d decoded-pixel sets with conflicting truth; unique-pixel sensitivity uses the first saved record.',x.Dataset,x.Task,conflicts);
            availability=[availability;table(x.Dataset,x.Task,x.Model,x.Seed,"unique_pixel","first_record_with_"+string(conflicts)+"_truth_conflicts",VariableNames={'Dataset','Task','Model','Seed','Analysis','Status'})]; %#ok<AGROW>
        end
    else
        availability=[availability;table(x.Dataset,x.Task,x.Model,x.Seed,"unique_pixel","unavailable_missing_pixel_hash",VariableNames={'Dataset','Task','Model','Seed','Analysis','Status'})]; %#ok<AGROW>
    end
    % One randomly selected scan per patient, once, before considering outcomes.
    if ismember('OneScanPerPatientSelected',I.Properties.VariableNames)
        one=double(I.OneScanPerPatientSelected);
        assert(all(accumarray(pi,one)==1),'Saved one-scan selection must contain one scan per patient.');
    else
        stream=RandStream('mt19937ar','Seed',double(c.bootstrapSeed)+101); one=zeros(n,1);
        for patient=1:max(pi)
            ix=find(pi==patient); [~,o]=sort(I.ImageID(ix)); ix=ix(o); one(ix(randi(stream,numel(ix))))=1;
        end
    end
    weights{end+1}=one; analyses(end+1)="one_scan_per_patient"; %#ok<AGROW>
    for carrier=reshape(unique(I.Carrier),1,[])
        if strlength(carrier)==0, continue; end
        weights{end+1}=double(I.Carrier==carrier); analyses(end+1)="carrier_"+carrier; %#ok<AGROW>
    end
    for l=1:L
        correct=P(:,l)==y; refCorrect=ref==y; switched=P(:,l)~=ref;
        ctw=refCorrect & ~correct; wtc=~refCorrect & correct; ww=~refCorrect & ~correct & switched;
        assert(isequal(double(correct)-double(refCorrect),double(wtc)-double(ctw)),'Paired accuracy identity failed.');
        confidence=max(x.Scores(:,:,l),[],2); sorted=sort(x.Scores(:,:,l),2,'descend'); margin=sorted(:,1)-sorted(:,2);
        e=table(repmat(x.Dataset,n,1),repmat(x.Task,n,1),repmat(x.Model,n,1),repmat(x.Seed,n,1),I.ImageID,I.PatientID,I.GroupID,I.Truth, ...
            reshape(x.ClassNames(ref),[],1),reshape(x.ClassNames(P(:,l)),[],1),repmat(l,n,1),repmat(x.Levels.Name(l),n,1),repmat(x.Levels.Codec(l),n,1), ...
            repmat(x.Levels.Setting(l),n,1),correct,refCorrect,switched,ctw,wtc,ww,confidence,margin,x.Rate.BPP(:,l),x.Rate.Bytes(:,l), ...
            x.Rate.PSNR(:,l),x.Rate.SSIM(:,l),I.Carrier,VariableNames={'Dataset','Task','Model','Seed','ImageID','PatientID','GroupID','Truth','ReferencePrediction','Prediction', ...
            'Level','Name','Codec','Setting','Correct','ReferenceCorrect','Switched','CorrectToWrong','WrongToCorrect','WrongWrongSwitch','Confidence','Margin','BPP','Bytes','PSNR','SSIM','Carrier'});
        e.EqualPatientWeight=weights{2}; e.OneScanPerPatientSelected=logical(one);
        e.ReferenceConfidence=max(x.Scores(:,:,1),[],2);
        refSorted=sort(x.Scores(:,:,1),2,'descend'); e.ReferenceMargin=refSorted(:,1)-refSorted(:,2);
        e.FrozenThreshold=nan(n,1); if x.TaskType=="biomarker", e.FrozenThreshold(:)=x.Thresholds; end
        current=x.Scores(:,:,l); original=x.Scores(:,:,1);
        e.DecisionScore=current(sub2ind([n K],(1:n)',P(:,l)));
        e.ReferenceDecisionScore=original(sub2ind([n K],(1:n)',ref));
        e.ThresholdDistance=nan(n,1); e.ReferenceThresholdDistance=nan(n,1);
        if x.TaskType=="biomarker"
            e.ThresholdDistance=abs(current(:,2)-x.Thresholds);
            e.ReferenceThresholdDistance=abs(original(:,2)-x.Thresholds);
        end
        for idField=["EyeID","Visit","VolumeID"]
            e.(idField)=repmat("",n,1);
            if ismember(idField,string(I.Properties.VariableNames)), e.(idField)=string(I.(idField)); end
        end
        uniqueIndex=find(analyses=="unique_pixel",1); e.UniquePixelSelected=nan(n,1);
        if ~isempty(uniqueIndex), e.UniquePixelSelected=weights{uniqueIndex}; end
        paired=[paired;e]; %#ok<AGROW>
        for a=1:numel(weights)
            v=weights{a}; [point,rep,names]=metrics(x,y,P,gi,C,W,v,l);
            meta=metadata(x,l,analyses(a),"ALL",nnz(v),numel(unique(gi(v>0))),rare);
            meta.NPatients=numel(unique(I.PatientID(v>0)));
            summary=[summary;rows(meta,names,point,rep,alpha,1)]; %#ok<AGROW>
            acc=accumulate(acc,meta,names,point,rep,x.Seed,I.ImageID+"|"+I.GroupID+"|"+I.Truth);
            if a==1
                for k=1:K
                    vk=v.*double(y==k); if ~any(vk), continue; end
                    [pt,rp,ns]=metrics(x,y,P,gi,C,W,vk,l);
                    mt=metadata(x,l,analyses(a),x.ClassNames(k),nnz(vk),numel(unique(gi(vk>0))),rare);
                    mt.NPatients=numel(unique(I.PatientID(vk>0)));
                    truthTable=[truthTable;rows(mt,ns,pt,rp,alpha,1)]; %#ok<AGROW>
                    acc=accumulate(acc,mt,ns,pt,rp,x.Seed,I.ImageID+"|"+I.GroupID+"|"+I.Truth);
                end
            end
        end
        % Raw direction counts retain truth and whether an error was introduced.
        for t=0:K
            mask=true(n,1); truthName="ALL"; if t>0, mask=y==t; truthName=x.ClassNames(t); end
            for from=1:K
                den=nnz(mask & ref==from); if den==0 && t>0, continue; end
                for to=1:K
                    if from==to, continue; end
                    event=mask & ref==from & P(:,l)==to; count=nnz(event);
                    row=table(x.Dataset,x.Task,x.Model,x.Seed,l,x.Levels.Name(l),x.Levels.Codec(l),x.Levels.Setting(l),truthName,x.ClassNames(from),x.ClassNames(to), ...
                        count,den,count/den,nnz(event & ctw),nnz(event & wtc),nnz(event & ww),nnz(event)/nnz(mask), ...
                        VariableNames={'Dataset','Task','Model','Seed','Level','Name','Codec','Setting','Truth','From','To','Count','ReferenceFromCount','RowProportion','CorrectToWrongCount','WrongToCorrectCount','WrongWrongCount','TruthDenominatorRate'});
                    directions=[directions;row]; %#ok<AGROW>
                    if t==0
                        allWeights=[ones(1,n);W]; counts=allWeights*double(event);
                        total=sum(allWeights,2);
                        q=[counts,counts./total,counts./(allWeights*double(ref==from)),(allWeights*double(event & ctw))./total];
                        mt=metadata(x,l,"image_weighted","ALL",n,G,rare); mt.From=x.ClassNames(from); mt.To=x.ClassNames(to);
                        mt.NPatients=numel(unique(I.PatientID));
                        ns=["Count","PopulationRate","RowConditionalRate","CorrectToWrongPopulationRate"];
                        directionCI=[directionCI;rows(mt,ns,q(1,:),q(2:end,:),alpha,1)]; %#ok<AGROW>
                        dirAcc=accumulate(dirAcc,mt,ns,q(1,:),q(2:end,:),x.Seed,I.ImageID+"|"+I.GroupID+"|"+I.Truth);
                    end
                end
            end
        end
        incoming=accumarray(P(switched,l),1,[K 1]); refDist=accumarray(ref,1,[K 1]);
        for k=1:K
            share=NaN; if any(switched), share=incoming(k)/nnz(switched); end
            row=table(x.Dataset,x.Task,x.Model,x.Seed,l,x.Levels.Name(l),x.ClassNames(k),incoming(k),nnz(switched),share,refDist(k)/n, ...
                VariableNames={'Dataset','Task','Model','Seed','Level','Name','Destination','IncomingSwitchCount','SwitchCount','SwitchDestinationShare','ReferencePredictionShare'});
            destination=[destination;row]; %#ok<AGROW>
        end
    end
    fprintf('Paired analysis: %s / %s / %s seed%d (%d scans, %d groups)\n',x.Dataset,x.Task,x.Model,x.Seed,n,G);
end
for j=1:numel(dirAcc)
    z=dirAcc(j); mt=z.Metadata; mt.Seed=NaN;
    directionCI=[directionCI;rows(mt,z.MetricNames,mean(z.Point,1),mean(z.Replicates,3),alpha,numel(z.Seeds))]; %#ok<AGROW>
end
for j=1:numel(acc)
    z=acc(j); mt=z.Metadata; mt.Seed=NaN;
    pt=mean(z.Point,1); rp=mean(z.Replicates,3);
    row=rows(mt,z.MetricNames,pt,rp,alpha,numel(z.Seeds));
    if mt.Truth=="ALL", summary=[summary;row]; else, truthTable=[truthTable;row]; end %#ok<AGROW>
end
R=struct('Summary',summary,'Truth',truthTable,'Directions',directions,'DirectionCI',directionCI,'Destination',destination,'Paired',paired,'Availability',availability);
writetable(summary,fullfile(out,'summary_ci.csv')); writetable(truthTable,fullfile(out,'truth_specific_ci.csv'));
writetable(directions,fullfile(out,'directions.csv')); writetable(destination,fullfile(out,'destination_concentration.csv'));
writetable(directionCI,fullfile(out,'direction_cluster_ci.csv'));
writetable(paired,fullfile(out,'paired_events.csv')); if ~isempty(availability), writetable(availability,fullfile(out,'analysis_availability.csv')); end
save(fullfile(out,'cluster_draws.mat'),'draws','-v7.3'); save(fullfile(out,'analysis_tables.mat'),'R','-v7.3');
if ~isfield(c,'saveCanonical') || c.saveCanonical, save(fullfile(out,'canonical_scores.mat'),'D','-v7.3'); end
end

function mt=metadata(x,l,analysis,truth,n,g,rare)
mt=struct('Dataset',x.Dataset,'Task',x.Task,'Model',x.Model,'Seed',x.Seed,'Analysis',analysis,'Level',l,'Name',x.Levels.Name(l),'Codec',x.Levels.Codec(l),'Setting',x.Levels.Setting(l),'Truth',truth,'NImages',n,'NGroups',g,'SparseGroups',g<rare);
end
function T=rows(mt,names,p,r,alpha,nSeeds)
T=table; names=reshape(names,1,[]);
for k=1:numel(names)
    v=r(:,k); v=v(isfinite(v)); low=NaN; high=NaN;
    if ~isempty(v), low=percentile(v,alpha/2); high=percentile(v,1-alpha/2); end
    row=struct2table(mt); row.Metric=names(k); row.Estimate=p(k); row.Lower=low; row.Upper=high;
    row.NSeeds=nSeeds; row.ValidBootstrap=numel(v); row.BootstrapTotal=size(r,1); T=[T;row]; %#ok<AGROW>
end
end
function q=percentile(v,p)
v=sort(v(:)); h=1+(numel(v)-1)*p; a=floor(h); b=ceil(h); q=v(a)+(h-a)*(v(b)-v(a));
end
function A=accumulate(A,mt,names,p,r,seed,ids)
key=mt.Dataset+"|"+mt.Task+"|"+mt.Model+"|"+mt.Analysis+"|"+string(mt.Level)+"|"+mt.Truth;
if isfield(mt,'From'), key=key+"|"+mt.From+"|"+mt.To; end
j=find(strcmp([A.Key],key),1);
if isempty(j)
    j=numel(A)+1; A(j).Key=key; A(j).Point=p; A(j).Replicates=r; A(j).Metadata=mt; A(j).Seeds=seed; A(j).MetricNames=names; A(j).ImageIDs=ids;
else
    assert(isequal(A(j).ImageIDs,ids),'Seed averaging requires identical ordered cohorts.');
    assert(~ismember(seed,A(j).Seeds),'Duplicate seed in architecture/task.');
    A(j).Point(end+1,:)=p; A(j).Replicates(:,:,end+1)=r; A(j).Seeds(end+1)=seed;
end
end
function [point,rep,names]=metrics(x,y,P,gi,C,W,v,l)
n=numel(y); K=numel(x.ClassNames); weights=[v'; W.*v']; den=sum(weights,2);
ref=P(:,1); p=P(:,l); rc=ref==y; correct=p==y; sw=p~=ref;
ctw=rc & ~correct; wtc=~rc & correct; ww=~rc & ~correct & sw;
S=x.Scores(:,:,l); confidence=max(S,[],2); a=sort(S,2,'descend'); margin=a(:,1)-a(:,2);
Y=zeros(n,K); Y(sub2ind([n K],(1:n)',y))=1; brier=sum((S-Y).^2,2);
z=[double(correct),double(correct)-double(rc),double(sw),double(ctw),double(wtc),double(ww)];
M=(weights*z)./den;
M(:,7)=(weights*double(ctw))./(weights*double(rc)); M(:,8)=(weights*double(wtc))./(weights*double(~rc));
auc=nan(size(weights,1),K); validClass=false(1,K);
for k=1:K
    validClass(k)=any(v>0 & y==k) && any(v>0 & y~=k);
    if validClass(k), auc(:,k)=p1_auc_batch(y==k,S(:,k),weights); end
end
if any(validClass), M(:,9)=mean(auc(:,validClass),2); else, M(:,9)=NaN; end
M(:,10:13)=(weights*[brier confidence margin x.Rate.BPP(:,l)])./den;
M(:,14)=1-(weights*x.Rate.Bytes(:,l))./(weights*x.Rate.Bytes(:,1));
G=size(C,2); present=accumarray(gi,double(v>0),[G 1])>0; event=accumarray(gi,double(v>0 & sw),[G 1])>0;
M(:,15)=[sum(event)/sum(present); (C*double(event))./(C*double(present))];
dest=zeros(size(weights,1),K); referenceDist=dest;
for k=1:K
    dest(:,k)=weights*double(sw & p==k); referenceDist(:,k)=(weights*double(ref==k))./den;
end
dest=dest./sum(dest,2); M(:,16)=max(dest,[],2); M(:,17)=sum(dest.^2,2); M(:,18)=sum(referenceDist.^2,2);
M(den==0,:)=NaN; point=M(1,:); rep=M(2:end,:);
names=["Accuracy","AccuracyChange","SwitchRate","CorrectToWrong","WrongToCorrect","WrongWrongSwitch", ...
    "CorrectToWrongConditional","WrongToCorrectConditional","MacroAUROC","Brier","Confidence","Margin","BPP","ByteSaving","GroupAnySwitch", ...
    "TopSwitchDestinationShare","SwitchDestinationHHI","ReferencePredictionHHI"];
end
