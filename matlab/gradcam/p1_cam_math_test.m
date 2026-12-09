function p1_cam_math_test
% Synthetic map/matching checks only. No patient or network is accessed.
A=[0 1;2 3]; q=p1_cam_metrics(A,A,.25);
assert(abs(q.RankCorrelation-1)<1e-12 && q.TopOverlap==1 && q.DistributionTV==0);
q=p1_cam_metrics(A,2*A,.25);
assert(abs(q.RankCorrelation-1)<1e-12 && q.TopOverlap==1 && q.DistributionJS==0 && q.RawRelativeL1==1);
q=p1_cam_metrics([1 0;0 0],[0 0;0 1],.25);
assert(q.TopOverlap==0 && q.DistributionTV==1 && q.DistributionJS==1);
q=p1_cam_metrics(zeros(2),ones(2),.2);
assert(q.ReferenceZero && isnan(q.RankCorrelation) && isnan(q.TopOverlap));
q=p1_cam_metrics(ones(2),ones(2),.5);
assert(q.ReferenceConstant && isnan(q.RankCorrelation) && q.TopOverlap==1 && q.ReferenceBoundaryTied);
D=fixture; c=struct('mode','quick'); g=p1_gradcam_defaults(c); g.maxPairs=10;
P=p1_cam_select(D,g); P2=p1_cam_select(D,g); assert(isequal(P,P2));
assert(height(P)==2 && all(P.Matched));
assert(all(P.SwitcherGroup~=P.ControlGroup));
assert(all(P.SourceClass=="NO") && all(P.DestinationClass=="DME"));
assert(all(P.ControlRow==2));
% Equal-confidence candidates must sort by ID and retain their source row.
tie=fixture; tie.Images.ImageID(2:3)=["z";"b"];
tie.Scores(3,:,1)=[.11 .89];
tie.Scores(3,:,2)=tie.Scores(3,:,1); tie.Scores(3,:,3)=tie.Scores(3,:,1);
Q=p1_cam_select(tie,g); assert(height(Q)==2 && all(Q.ControlRow==3));
assert(all(Q.ControlID=="b"),'Confidence ties must resolve to the matching original row.');
D.Images.Truth(2:4)="DME"; U=p1_cam_select(D,g); assert(all(~U.Matched));
V=coverageFixture; g.maxPairs=18;
P=p1_cam_select(V,g); olive=P(P.Dataset=="OLIVES",:);
assert(numel(unique(P.Dataset))==3 && numel(unique(olive.Task))==5);
assert(numel(unique(olive.LevelName))>=2 && numel(unique(olive.DestinationClass))==2);
fprintf('Grad-CAM synthetic map and matching tests passed; no real map computed.\n');
end

function V=coverageFixture
base=fixture;
base.Levels=table(["Reference";"JPEG_Q20";"JPEG_Q10";"JPEG2000_CR80"], ...
    ["reference";"jpeg";"jpeg";"jp2"],[NaN;20;10;80], ...
    'VariableNames',{'Name','Codec','Setting'});
base.Scores=zeros(4,2,4); base.Scores(:,:,1)=[.9 .1;.89 .11;.1 .9;.11 .89];
for l=2:4, base.Scores(:,:,l)=[.1 .9;.89 .11;.9 .1;.11 .89]; end
base.Dataset="OCTDL"; V=repmat(base,7,1); V(2).Dataset="Kermany";
for j=3:7
    V(j).Dataset="OLIVES"; V(j).Model="resnet50"; V(j).Seed=22;
    V(j).Task="biomarker_"+(j-2); V(j).TaskType="biomarker";
    V(j).ClassNames=["absent" "present"]; V(j).Images.Truth(:)="absent";
    V(j).Thresholds=.5; V(j).TargetIndex=j-2;
end
end

function D=fixture
D=struct('Dataset',"synthetic",'Task',"DME_NO",'Model',"resnet50",'Seed',22, ...
    'ClassNames',["DME" "NO"],'TaskType',"multiclass",'Thresholds',[], ...
    'TargetIndex',[],'Scores',zeros(4,2,3));
D.Images=table(["a";"b";"c";"d"],repmat("",4,1),["p1";"p2";"p3";"p4"], ...
    ["g1";"g2";"g3";"g4"],repmat("NO",4,1),["h1";"h2";"h3";"h4"], ...
    'VariableNames',{'ImageID','Path','PatientID','GroupID','Truth','PixelHash'});
D.Levels=table(["Reference";"JPEG_Q20";"JPEG_Q10"],["reference";"jpeg";"jpeg"],[NaN;20;10], ...
    'VariableNames',{'Name','Codec','Setting'});
D.Scores(:,:,1)=[.1 .9;.11 .89;.3 .7;.4 .6];
D.Scores(:,:,2)=[.8 .2;.12 .88;.3 .7;.4 .6]; D.Scores(:,:,3)=D.Scores(:,:,2);
end
