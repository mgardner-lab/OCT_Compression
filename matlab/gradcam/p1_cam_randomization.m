function R=p1_cam_randomization(N,X,target,trained,g,P,role,id)
% A model-parameter sanity check on a value copy, not a faithfulness proof.
R=P(:,{'PairID','CohortIndex','Dataset','Task','Model','Seed','LevelName'});
R.Role=role; R.ImageID=id; R.Control="parameter_randomization";
R.MaxScoreDifference=NaN; R.MaxMapDifference=NaN; R.Passed=false;
R.WithinSavedScoreTolerance=true; R.Status="not_run";
R.Note="Parameter randomization requested; a zero map is inconclusive, not a pass."; R.LabelsAgree=true;
if ~g.runParameterRandomization
    R.Status="disabled_requires_review"; R.Note="Parameter-randomization check explicitly disabled in configuration."; return;
end
if ~isa(N.net,'dlnetwork')
    R.Status="unsupported_network_requires_review";
    R.Note="Safe copied-network dlupdate path is implemented for dlnetwork only."; return;
end
old=rng; cleanup=onCleanup(@()rng(old));
rng(g.seed+P.CohortIndex,'twister');
try
    randomized=N; randomized.net=dlupdate(@(x)x.*0+g.randomizationScale.*randn(size(x),'single'),N.net);
    [map,~]=p1_cam_map(randomized,X,target); q=p1_cam_metrics(trained,map,g.topFraction);
    R.MaxMapDifference=max(abs(trained-map),[],'all');
    changed=R.MaxMapDifference>g.mapAbsoluteTolerance+g.mapRelativeTolerance*max(abs(trained),[],'all');
    R.Passed=changed && ~q.ReferenceZero && ~q.CompressedZero;
    if q.ReferenceZero || q.CompressedZero
        R.Status="inconclusive_zero_map_requires_review";
    elseif ~changed
        R.Status="unchanged_map_requires_review";
    else
        R.Status="parameter_sensitive_not_faithfulness_validation";
    end
    R.Note="All learnable tensors randomized on an unsaved copy; BN running states retained. Rank correlation="+q.RankCorrelation+"; overlap="+q.TopOverlap;
catch exception
    R.Status="failed_requires_review"; R.Note=string(exception.identifier)+": "+string(exception.message);
end
end
