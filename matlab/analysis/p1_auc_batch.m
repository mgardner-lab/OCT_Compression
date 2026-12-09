function a=p1_auc_batch(y,s,W)
% Exact weighted binary AUROC; rows of W are paired resampling weights.
% Tied scores receive half credit. One-class replicates return NaN.
y=logical(y(:)); s=double(s(:)); W=double(W);
assert(size(W,2)==numel(y) && numel(s)==numel(y));
assert(all(isfinite(s)) && all(isfinite(W(:))) && all(W(:)>=0));
[v,o]=sort(s); z=y(o); [~,~,ties]=unique(v);
G=sparse((1:numel(y))',ties,ones(numel(y),1),numel(y),max(ties));
P=(W(:,o).*double(z'))*G; N=(W(:,o).*double(~z'))*G;
den=sum(P,2).*sum(N,2); a=sum(P.*(cumsum(N,2)-.5*N),2)./den;
a(den==0)=NaN;
end
