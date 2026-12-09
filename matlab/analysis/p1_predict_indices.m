function P=p1_predict_indices(x)
% Never retune a threshold on the compressed/test cohort.
if x.TaskType=="biomarker"
    assert(isscalar(x.Thresholds) && numel(x.ClassNames)==2);
    P=1+reshape(x.Scores(:,2,:)>=x.Thresholds,height(x.Images),height(x.Levels));
else
    [~,P]=max(x.Scores,[],2); P=reshape(P,height(x.Images),height(x.Levels));
end
end
