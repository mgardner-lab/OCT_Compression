function q=p1_cam_metrics(A,B,fraction)
% Native-grid spatial metrics; no upsampling or panel-specific rescaling.
% Rank ties are averaged; top-area ties use original linear-index order.
if nargin<3, fraction=.2; end
assert(isequal(size(A),size(B)) && ismatrix(A));
assert(all(isfinite(A),'all') && all(isfinite(B),'all'));
a=max(double(A(:)),0); b=max(double(B(:)),0);
q=struct('RankCorrelation',NaN,'TopOverlap',NaN,'TopJaccard',NaN, ...
    'DistributionTV',NaN,'DistributionJS',NaN,'RawRelativeL1',NaN, ...
    'ReferenceRawMaximum',max(A,[],'all'),'CompressedRawMaximum',max(B,[],'all'), ...
    'ReferencePositiveMass',sum(a),'CompressedPositiveMass',sum(b), ...
    'ReferenceZero',~any(a),'CompressedZero',~any(b), ...
    'ReferenceConstant',all(a==a(1)),'CompressedConstant',all(b==b(1)), ...
    'ReferenceBoundaryTied',false,'CompressedBoundaryTied',false, ...
    'GridHeight',size(A,1),'GridWidth',size(A,2));
if sum(abs(A),'all')>0
    q.RawRelativeL1=sum(abs(double(A)-double(B)),'all')/sum(abs(double(A)),'all');
end
if ~q.ReferenceZero && ~q.CompressedZero
    ra=averageRanks(a); rb=averageRanks(b);
    ra=ra-mean(ra); rb=rb-mean(rb); denom=sqrt(sum(ra.^2)*sum(rb.^2));
    if denom>0, q.RankCorrelation=sum(ra.*rb)/denom; end
    k=max(1,ceil(numel(a)*fraction));
    [~,ia]=sortrows([-a (1:numel(a))'],[1 2]);
    [~,ib]=sortrows([-b (1:numel(b))'],[1 2]);
    overlap=numel(intersect(ia(1:k),ib(1:k)));
    q.TopOverlap=overlap/k; q.TopJaccard=overlap/(2*k-overlap);
    if k<numel(a)
        q.ReferenceBoundaryTied=a(ia(k))==a(ia(k+1));
        q.CompressedBoundaryTied=b(ib(k))==b(ib(k+1));
    end
    pa=a/sum(a); pb=b/sum(b); m=(pa+pb)/2;
    q.DistributionTV=sum(abs(pa-pb))/2;
    q.DistributionJS=(kl(pa,m)+kl(pb,m))/2;
end
end

function r=averageRanks(x)
[v,order]=sort(x); r=zeros(size(x)); first=1;
while first<=numel(v)
    last=first; while last<numel(v) && v(last+1)==v(first), last=last+1; end
    r(order(first:last))=(first+last)/2; first=last+1;
end
end

function v=kl(p,q)
hit=p>0; v=sum(p(hit).*log2(p(hit)./q(hit)));
end
