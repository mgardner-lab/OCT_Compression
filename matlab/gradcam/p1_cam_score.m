function [s,prediction]=p1_cam_score(N,X,A)
% Singleton execution context is recorded, never silently alters saved labels.
if isa(N.net,'dlnetwork')
    z=predict(N.net,dlarray(single(X),'SSCB'));
else
    z=predict(N.net,single(X),'ExecutionEnvironment','cpu');
end
if isa(z,'dlarray'), z=extractdata(z); end
if isa(z,'gpuArray'), z=gather(z); end
z=double(z(:))';
if N.multilabel
    assert(numel(z)>=N.targetIndex); z=z(N.targetIndex); s=[1-z z];
    index=1+double(z>=double(A.Thresholds));
else
    s=z; assert(numel(s)==numel(A.ClassNames)); [~,index]=max(s);
end
assert(all(isfinite(s)) && all(s>=-1e-6 & s<=1+1e-6),'Invalid network probabilities.');
classes=string(A.ClassNames); prediction=classes(index);
end
