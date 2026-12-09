function p1_math_smoke_test()
% Synthetic arithmetic/weighting/integration tests only; no real model loaded.
y=[false;true;false;true]; s=[.2;.6;.6;.9]; W=[1 1 1 1;2 3 1 4;0 1 0 2];
a=p1_auc_batch(y,s,W);
for r=1:2
    num=0; den=0;
    for i=find(y)'
        for j=find(~y)'
            num=num+W(r,i)*W(r,j)*(double(s(i)>s(j))+.5*double(s(i)==s(j)));
            den=den+W(r,i)*W(r,j);
        end
    end
    assert(abs(a(r)-num/den)<1e-12,'Weighted/tied AUROC failed.');
end
assert(isnan(a(3)),'One-class bootstrap AUROC must be undefined.');
classes=["A","B","C"]; truth=[1;1;2;2;3;3;1;2]; ref=[1;1;2;2;3;1;2;1]; pred=[1;2;1;2;3;3;3;2];
n=numel(truth); scores=.05*ones(n,3,2);
for i=1:n, scores(i,ref(i),1)=.9; scores(i,pred(i),2)=.9; end
I=table("image"+string((1:n)'),repmat("synthetic",n,1),"patient"+string(ceil((1:n)'/2)),"group"+string(ceil((1:n)'/2)), ...
    reshape(classes(truth),[],1),"hash"+string((1:n)'),100*ones(n,1),repmat("png",n,1), ...
    VariableNames={'ImageID','Path','PatientID','GroupID','Truth','PixelHash','RefBytes','Carrier'});
levels=table(["Reference";"JPEG Q10"],["reference";"jpeg"],[NaN;10],VariableNames={'Name','Codec','Setting'});
x=struct('Dataset',"synthetic",'Task',"three_class",'Model',"fixed",'Seed',11,'ClassNames',classes,'Images',I,'Scores',scores,'Levels',levels, ...
    'Paths',repmat("synthetic",n,2),'Rate',struct('Bytes',[100*ones(n,1),20*ones(n,1)],'BPP',[8*ones(n,1),1.6*ones(n,1)],'PSNR',[Inf(n,1),20*ones(n,1)],'SSIM',[ones(n,1),.8*ones(n,1)]), ...
    'CheckpointPath',"",'Thresholds',[],'TargetIndex',[],'TaskType',"multiclass",'InputSize',[224 224 3],'NetVariable',"net");
D=[x;x]; D(2).Seed=22; c=struct('bootstrap',40,'bootstrapSeed',1201,'alpha',.05,'saveCanonical',false);
out=tempname; mkdir(out); cleanup=onCleanup(@()rmdir(out,'s'));
R=p1_analyze(c,D,out); T=R.Summary;
base=T.Analysis=="image_weighted" & T.Level==2 & T.Seed==11;
assert(abs(T.Estimate(base & T.Metric=="AccuracyChange"))<1e-12);
assert(abs(T.Estimate(base & T.Metric=="SwitchRate")-5/8)<1e-12);
assert(abs(T.Estimate(base & T.Metric=="CorrectToWrong")-2/8)<1e-12);
assert(abs(T.Estimate(base & T.Metric=="WrongToCorrect")-2/8)<1e-12);
assert(abs(T.Estimate(base & T.Metric=="WrongWrongSwitch")-1/8)<1e-12);
fit=T(base & T.Metric=="SwitchRate",:); averaged=T(T.Analysis=="image_weighted" & T.Level==2 & isnan(T.Seed) & T.Metric=="SwitchRate",:);
assert(averaged.NSeeds==2 && fit.Lower==averaged.Lower && fit.Upper==averaged.Upper,'Shared-draw seed mean failed.');
z=x; z.ClassNames=["absent","present"]; z.Thresholds=.7; z.TaskType="biomarker"; z.Scores=repmat(reshape([.4 .6],1,2,1),n,1,2);
assert(all(p1_predict_indices(z)==1,'all'),'Frozen biomarker threshold must override argmax.');
fprintf('Paper-1 synthetic paired-endpoint, shared-bootstrap and weighted AUROC tests passed.\n');
end
