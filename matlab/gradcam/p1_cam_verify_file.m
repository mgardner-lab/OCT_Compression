function [path,actual,expected]=p1_cam_verify_file(A,i,l)
% Require the exact existing bytes recorded at the original scored inference.
path=string(A.Paths(i,l));
if strlength(path)==0 || ~isfile(path)
    error('OCT:GradCAMMissingScoredFile','Missing original scored file: %s',path);
end
if l==1 && path~=string(A.Images.Path(i))
    error('OCT:GradCAMReferencePathMismatch','Reference path differs from scored Paths.');
end
if ~isfield(A,'Rate') || ~isfield(A.Rate,'FileSHA256') || ...
        size(A.Rate.FileSHA256,1)<i || size(A.Rate.FileSHA256,2)<l
    error('OCT:GradCAMMissingRecordedHash','Original inference has no recorded file hash.');
end
expected=lower(string(A.Rate.FileSHA256(i,l)));
if strlength(expected)~=64 || isempty(regexp(char(expected),'^[0-9a-f]{64}$','once'))
    error('OCT:GradCAMInvalidRecordedHash','Invalid recorded SHA-256.');
end
actual=lower(p1_hash_file(path));
if actual~=expected
    error('OCT:GradCAMFileHashMismatch','Scored file changed: %s',path);
end
end
