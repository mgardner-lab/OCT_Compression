function [M,N]=p1_cam_map(N,X,target)
% Freeze the chosen feature layer after the first map in this cohort.
if strlength(N.featureLayer)==0
    [M,feature,reduction]=gradCAM(N.net,single(X),target, ...
        ReductionLayer=N.reductionLayer,OutputUpsampling='none',ExecutionEnvironment='cpu');
    N.featureLayer=string(feature);
else
    [M,feature,reduction]=gradCAM(N.net,single(X),target, ...
        FeatureLayer=N.featureLayer,ReductionLayer=N.reductionLayer, ...
        OutputUpsampling='none',ExecutionEnvironment='cpu');
    assert(string(feature)==N.featureLayer);
end
assert(string(reduction)==N.reductionLayer,'Grad-CAM target is not the frozen logit layer.');
if isa(M,'dlarray'), M=extractdata(M); end
if isa(M,'gpuArray'), M=gather(M); end
M=double(M); assert(ismatrix(M) && all(isfinite(M),'all'),'Nonfinite/nonspatial Grad-CAM.');
end
