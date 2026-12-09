function out=run_paper1_gradcam(c,D)
% Controlled, exploratory explanation analysis of already scored cohorts.
assert(nargin==2,'Use run_gradcam_reproduction with completed inference runs.');
g=p1_gradcam_defaults(c);
assert(ismember(exist('gradCAM','file'),[2 3 6]),'Deep Learning Toolbox gradCAM is required.');
if isfield(g,'executionRoot')
    out=string(g.executionRoot); assert(isfolder(out) && ~isfolder(fullfile(out,'maps')));
else
    out=fullfile(g.outputRoot,string(datetime('now',Format='yyyyMMdd_HHmmss_SSS')));
    assert(~isfolder(out)); mkdir(out);
end
mkdir(fullfile(out,'maps'));
if isfield(g,'lockedSelectionFile')
    selected=load(g.lockedSelectionFile,'P'); P=selected.P;
else
    P=p1_cam_select(D,g); writetable(P,fullfile(out,'selection_locked_before_gradcam.csv'));
end
save(fullfile(out,'selection_config.mat'),'P','g','-v7');
if isempty(P), error('No eligible switching/control pairs. Inspect level/model filters.'); end
assert(any(P.Matched),'No eligible stable control matched. Inspect the saved selection manifest.');
fprintf('Grad-CAM selected %d pairs (%d matched); capped secondary analysis.\n',height(P),sum(P.Matched));
results=table; diagnostics=table; networks=cell(numel(D),1); figures=0;
randomizationDone=false(numel(D),1); pairStatus=strings(height(P),1);
for p=1:height(P)
    if ~P.Matched(p), pairStatus(p)="unmatched"; continue; end
    d=P.CohortIndex(p); A=D(d); l=P.Level(p);
    try
    if isempty(networks{d}), networks{d}=p1_cam_network(A,g); end
    N=networks{d}; cases=cell(2,1); pairFailed=false; rejection="";
    if strcmpi(string(A.TaskType),'biomarker')
        targets=N.targetIndex; targetNames=string(A.Task)+" presence-logit"; roles="presence";
    else
        targets=[find(string(A.ClassNames)==P.SourceClass(p)),find(string(A.ClassNames)==P.DestinationClass(p))];
        assert(numel(targets)==2); targetNames=[P.SourceClass(p) P.DestinationClass(p)]; roles=["source" "destination"];
    end
    rows=[P.SwitcherRow(p),P.ControlRow(p)]; roleNames=["switcher" "stable_control"];
    for member=1:2
        i=rows(member); role=roleNames(member);
        [path,regenerated]=p1_cam_condition(A,i,l,fullfile(out,'reconstructions',"cohort"+d));
        referencePath=p1_cam_verify_file(A,i,1);
        [Xr,Ar]=p1_cam_input(referencePath,N,A.Dataset);
        [Xc,Ac]=p1_cam_input(path,N,A.Dataset);
        [sr,pr]=p1_cam_score(N,Xr,A); [sc,pc]=p1_cam_score(N,Xc,A);
        [srepeat,prepeat]=p1_cam_score(N,Xr,A);
        savedR=reshape(double(A.Scores(i,:,1)),1,[]); savedC=reshape(double(A.Scores(i,:,l)),1,[]);
        [replayPassed,replayStatus,scoreDiff,labelsAgree]=p1_cam_replay_guard( ...
            sr,sc,savedR,savedC,pr,pc,savedLabel(A,i,1),savedLabel(A,i,l),g.savedScoreTolerance);
        diag=diagnosticRow(P(p,:),role,string(A.Images.ImageID(i)),"saved_score_replay", ...
            scoreDiff,NaN,replayPassed,"Both label agreement and unchanged <=5e-6 probability tolerance are mandatory.");
        diag.WithinSavedScoreTolerance=scoreDiff<=g.savedScoreTolerance;
        diag.Status=replayStatus; diag.LabelsAgree=labelsAgree;
        diagnostics=[diagnostics;diag]; %#ok<AGROW>
        if ~replayPassed
            warning('OCT:GradCAMReplay','Strict saved/fresh replay rejected %s: %s.',A.Images.ImageID(i),replayStatus);
            pairFailed=true; rejection=replayStatus; continue;
        end
        maps=cell(numel(targets),2); controlsPassed=true;
        for t=1:numel(targets)
            [maps{t,1},N]=p1_cam_map(N,Xr,targets(t));
            [maps{t,2},N]=p1_cam_map(N,Xc,targets(t));
            q=p1_cam_metrics(maps{t,1},maps{t,2},g.topFraction);
            [repeat,N]=p1_cam_map(N,Xr,targets(t));
            png=fullfile(out,'reconstructions',sprintf('pair%04d_%s_lossless.png',P.PairID(p),role));
            if ~isfolder(fileparts(png)), mkdir(fileparts(png)); end
            imwrite(Ar,png,'png'); [Xp,Ap]=p1_cam_input(png,N,A.Dataset);
            assert(isequal(Ar,Ap) && isequal(Xr,Xp),'Lossless control changed decoded/input pixels.');
            [lossless,N]=p1_cam_map(N,Xp,targets(t)); [sp,pp]=p1_cam_score(N,Xp,A);
            base=maps{t,1}; repeatDiff=max(abs(base-repeat),[],'all');
            losslessDiff=max(abs(base-lossless),[],'all');
            tolerance=g.mapAbsoluteTolerance+g.mapRelativeTolerance*max(abs(base),[],'all');
            repeatPass=repeatDiff<=tolerance && max(abs(srepeat-sr))<=g.savedScoreTolerance && prepeat==pr;
            losslessPass=losslessDiff<=tolerance && max(abs(sp-sr))<=g.savedScoreTolerance && pp==pr;
            controlsPassed=controlsPassed && repeatPass && losslessPass;
            r=diagnosticRow(P(p,:),role,string(A.Images.ImageID(i)),"repeat_map_"+roles(t), ...
                max(abs(srepeat-sr)),repeatDiff,repeatPass,"Same input/target/layer; native-grid comparison.");
            diagnostics=[diagnostics;r]; %#ok<AGROW>
            r=diagnosticRow(P(p,:),role,string(A.Images.ImageID(i)),"lossless_map_"+roles(t), ...
                max(abs(sp-sr)),losslessDiff,losslessPass,"Decoded and preprocessed pixels exactly identical.");
            diagnostics=[diagnostics;r]; %#ok<AGROW>
            metadata=P(p,{'PairID','CohortIndex','Dataset','Task','Model','Seed','Level','LevelName','Codec','Setting'});
            metadata.Role=role; metadata.ImageID=string(A.Images.ImageID(i));
            metadata.GroupID=string(A.Images.GroupID(i)); metadata.Truth=string(A.Images.Truth(i));
            metadata.SourceClass=P.SourceClass(p); metadata.DestinationClass=P.DestinationClass(p);
            metadata.TargetRole=roles(t); metadata.TargetClass=targetNames(t); metadata.TargetIndex=targets(t);
            metadata.ReferencePrediction=pr; metadata.CompressedPrediction=pc;
            targetScoreIndex=targets(t);
            if N.multilabel
                targetScoreIndex=2;
                metadata.ReferenceFixedMargin=savedR(2)-double(A.Thresholds);
                metadata.CompressedFixedMargin=savedC(2)-double(A.Thresholds);
            else
                metadata.ReferenceFixedMargin=savedR(targets(1))-savedR(targets(2));
                metadata.CompressedFixedMargin=savedC(targets(1))-savedC(targets(2));
            end
            metadata.ReferenceTargetProbability=savedR(targetScoreIndex);
            metadata.CompressedTargetProbability=savedC(targetScoreIndex);
            metadata.FeatureLayer=N.featureLayer; metadata.ReductionLayer=N.reductionLayer;
            metadata.RegeneratedCompressedFile=regenerated; metadata.MaxSavedScoreDifference=scoreDiff;
            metadata.SavedScoreWithinTolerance=scoreDiff<=g.savedScoreTolerance;
            metadata.ControlsPassed=repeatPass && losslessPass; metadata.RowStatus="ok";
            results=[results;[metadata struct2table(q)]]; %#ok<AGROW>
        end
        item=struct('referenceImage',Ar,'compressedImage',Ac,'maps',{maps}, ...
            'targets',targets,'targetNames',targetNames,'referencePrediction',pr, ...
            'compressedPrediction',pc,'role',role,'id',string(A.Images.ImageID(i)), ...
            'referencePath',string(A.Images.Path(i)),'compressedPath',path, ...
            'referenceInput',Xr,'compressedInput',Xc,'freshReferenceScores',sr, ...
            'freshCompressedScores',sc,'savedReferenceScores',savedR,'savedCompressedScores',savedC, ...
            'controlsPassed',controlsPassed,'featureLayer',N.featureLayer,'reductionLayer',N.reductionLayer);
        cases{member}=item;
        save(fullfile(out,'maps',sprintf('pair%04d_%s.mat',P.PairID(p),role)),'item','-v7.3');
        if ~randomizationDone(d)
            diagnostics=[diagnostics;p1_cam_randomization(N,Xr,targets(1),maps{1,1},g,P(p,:),role,string(A.Images.ImageID(i)))]; %#ok<AGROW>
            randomizationDone(d)=true;
        end
    end
    networks{d}=N;
    if pairFailed || any(cellfun(@isempty,cases)), pairStatus(p)=rejection;
    else
        if all(cellfun(@(x)x.controlsPassed,cases)), pairStatus(p)="completed";
        else, pairStatus(p)="completed_controls_failed"; end
        if figures<g.maxExampleFigures && pairStatus(p)=="completed"
            p1_cam_plot_pair(cases,P(p,:),g,fullfile(out,sprintf('pair%04d',P.PairID(p)))); figures=figures+1;
        end
    end
    catch ME
        pairStatus(p)="excluded_execution_error";
        if startsWith(string(ME.identifier),"OCT:GradCAM")
            pairStatus(p)="excluded_"+erase(string(ME.identifier),"OCT:GradCAM");
        end
        r=diagnosticRow(P(p,:),"pair","","file_or_execution_guard",Inf,NaN,false,string(ME.message));
        r.Status=string(ME.identifier); r.WithinSavedScoreTolerance=false;
        diagnostics=[diagnostics;r]; %#ok<AGROW>
        warning('OCT:GradCAMExcludedPair','Pair %d excluded: %s',P.PairID(p),ME.message);
    end
    P.ExecutionStatus=pairStatus; writetable(P,fullfile(out,'pair_execution.csv'));
    if ~isempty(results), writetable(results,fullfile(out,'native_map_metrics.csv')); end
    if ~isempty(diagnostics), writetable(diagnostics,fullfile(out,'diagnostic_controls.csv')); end
    fprintf('Grad-CAM pair %d/%d | %s | %s\n',p,height(P),A.Dataset,pairStatus(p));
end
checkpointAudit=table;
for d=1:numel(networks)
    if isempty(networks{d}), continue; end
    N=networks{d}; after=p1_hash_file(N.checkpointPath);
    unchanged=after==N.checkpointSHA256;
    checkpointAudit=[checkpointAudit;table(string(D(d).Dataset),string(D(d).Task), ...
        N.checkpointPath,N.checkpointSHA256,after,unchanged, ...
        'VariableNames',{'Dataset','Task','CheckpointPath','BeforeSHA256','AfterSHA256','Unchanged'})]; %#ok<AGROW>
end
writetable(checkpointAudit,fullfile(out,'checkpoint_immutability.csv'));
assert(all(checkpointAudit.Unchanged),'A checkpoint changed during explanation; review all output.');
P.ExecutionStatus=pairStatus; writetable(P,fullfile(out,'pair_execution.csv'));
if ~isempty(results)
    good=P.PairID(P.ExecutionStatus=="completed"); results.RowStatus(~ismember(results.PairID,good))="excluded_pair";
    results.ParameterRandomizationStatus=repmat("not_evaluated_requires_review",height(results),1);
    results.ParameterRandomizationPassed=false(height(results),1);
    for d=reshape(unique(results.CohortIndex),1,[])
        r=diagnostics(diagnostics.CohortIndex==d & diagnostics.Control=="parameter_randomization",:);
        if isempty(r), continue; end
        hit=results.CohortIndex==d; results.ParameterRandomizationStatus(hit)=r.Status(1);
        results.ParameterRandomizationPassed(hit)=r.Passed(1);
    end
    writetable(results,fullfile(out,'native_map_metrics.csv'));
    [summary,paired]=p1_cam_summary(results,P,g);
    writetable(summary,fullfile(out,'paired_map_stability_summary.csv'));
    writetable(paired,fullfile(out,'paired_map_stability_differences.csv'));
    p1_cam_plot_summary(summary,fullfile(out,'cohort_map_stability'));
end
release=version; toolboxes=ver; save(fullfile(out,'execution.mat'),'g','P','release','toolboxes','-v7');
fprintf('Grad-CAM analysis saved: %s\nReview diagnostic_controls.csv, zero/constant maps and match rules before interpretation.\n',out);
end

function label=savedLabel(A,i,l)
s=reshape(A.Scores(i,:,l),1,[]);
if strcmpi(string(A.TaskType),'biomarker'), k=1+double(s(2)>=double(A.Thresholds)); else, [~,k]=max(s); end
names=string(A.ClassNames); label=names(k);
end

function R=diagnosticRow(P,role,id,name,scoreDifference,mapDifference,passed,note)
R=P(:,{'PairID','CohortIndex','Dataset','Task','Model','Seed','LevelName'});
R.Role=role; R.ImageID=id; R.Control=name; R.MaxScoreDifference=scoreDifference;
R.MaxMapDifference=mapDifference; R.Passed=logical(passed); R.WithinSavedScoreTolerance=true;
R.Status="evaluated"; R.Note=string(note); R.LabelsAgree=true;
end
