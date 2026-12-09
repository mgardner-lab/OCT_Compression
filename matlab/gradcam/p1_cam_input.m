function [X,A]=p1_cam_input(path,N,dataset)
% Same deterministic preprocessing for every condition, retaining uint8 range.
A=imread(path); assert(isa(A,'uint8'),'Reference/reconstruction must decode to uint8.');
assert(size(A,3)==1 || size(A,3)==3,'Only grayscale/RGB OCT is supported.');
assert(ismember(string(dataset),["Kermany_native4","OLIVES_replication"]), ...
    'This isolated runner only accepts the two new replication datasets.');
% Exact p1r_predict path for both new cohorts: RGB before deterministic ADS.
B=A; if size(B,3)==1, B=repmat(B,1,1,3); end
ds=augmentedImageDatastore(N.inputSize(1:2),B);
batch=read(ds); X=batch.input{1};
assert(isequal(size(X),N.inputSize),'Grad-CAM input shape does not match saved network.');
end
