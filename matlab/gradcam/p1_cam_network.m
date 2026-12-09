function N=p1_cam_network(A,g)
% Load an existing checkpoint; never change a checkpoint or input-layer norm.
assert(isfile(A.CheckpointPath),'Missing Grad-CAM checkpoint: %s',A.CheckpointPath);
S=load(A.CheckpointPath); variable="net";
if isfield(A,'NetVariable') && strlength(string(A.NetVariable))>0, variable=string(A.NetVariable); end
assert(isfield(S,variable),'Checkpoint does not contain %s.',variable); N.net=S.(variable);
N.inputSize=N.net.Layers(1).InputSize;
if isfield(A,'InputSize') && ~isempty(A.InputSize), N.inputSize=double(A.InputSize); end
if isfield(S,'inputSize'), assert(isequal(N.inputSize,double(S.inputSize))); end
N.featureLayer=string(g.featureLayer); N.reductionLayer=string(g.reductionLayer);
N.multilabel=strcmpi(string(A.TaskType),'biomarker');
N.targetIndex=[]; if N.multilabel, N.targetIndex=double(A.TargetIndex); end
N.outputNames=string.empty;
if isa(N.net,'dlnetwork'), N.outputNames=string(N.net.OutputNames); end
K=numel(A.ClassNames); if N.multilabel, K=5; end
% Replication checkpoints explicitly save the pre-activation layer name in
% targetIndex (a historical name; canonical D.TargetIndex is numeric).
for field=["reductionLayer" "targetIndex"]
    if strlength(N.reductionLayer)==0 && isfield(S,field) && ...
            (isstring(S.(field)) || ischar(S.(field)))
        candidate=string(S.(field));
        if isscalar(candidate) && any(string({N.net.Layers.Name})==candidate)
            N.reductionLayer=candidate;
        end
    end
end
if strlength(N.reductionLayer)==0
    for i=1:numel(N.net.Layers)
        layer=N.net.Layers(i);
        if isa(layer,'nnet.cnn.layer.FullyConnectedLayer') && layer.OutputSize==K
            N.reductionLayer=string(layer.Name);
        end
    end
end
if strlength(N.reductionLayer)==0 && isprop(N.net,'Connections')
    % Some architectures use a K-channel convolution instead of an FC head.
    % Target the actual input of the last probability activation, never its
    % output. The Grad-CAM API then differentiates this class-logit layer.
    for i=1:numel(N.net.Layers)
        layer=N.net.Layers(i); type=lower(string(class(layer)));
        if contains(type,'softmaxlayer') || contains(type,'sigmoidlayer')
            destination=string(N.net.Connections.Destination);
            destination=extractBefore(destination+"/",'/');
            hit=destination==string(layer.Name);
            if nnz(hit)==1
                source=string(N.net.Connections.Source(hit));
                N.reductionLayer=extractBefore(source+"/",'/');
            end
        end
    end
end
assert(strlength(N.reductionLayer)>0, ...
    'Set c.gradcam.reductionLayer to the actual pre-softmax/pre-sigmoid class-logit layer.');
if ~N.multilabel && isfield(S,'classNames')
    assert(isequal(string(S.classNames(:)),string(A.ClassNames(:))), ...
        'Checkpoint class order differs from canonical cohort class order.');
end
N.checkpointPath=string(A.CheckpointPath); N.checkpointSHA256=p1_hash_file(N.checkpointPath);
end
