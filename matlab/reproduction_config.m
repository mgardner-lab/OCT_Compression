function c=reproduction_config(cohort,mode)
% Frozen recipes used for the three experiments.
if nargin<1, cohort="octdl"; end
if nargin<2, mode="quick"; end
cohort=lower(string(cohort)); mode=lower(string(mode));
assert(ismember(cohort,["octdl","kermany","olives"]));
assert(ismember(mode,["quick","full"]));
p=study_paths(false); c=struct; c.root=fullfile(p.root,'matlab');
c.cohort=cohort; c.mode=mode; c.outputRoot=fullfile(p.output_root,'image_experiments',cohort);
c.imageRoot=p.(cohort+"_images"); c.checkpointRoot=fullfile(p.checkpoint_root,cohort);
c.partitionFile=fullfile(p.root,'data','partitions',cohort+".csv");
c.models=["resnet18","resnet50","mobilenetv2"]; c.seeds=[11 22 33];
c.epochs=15; c.batchSize=16; c.learningRate=1e-4; c.environment="cpu";
c.jpegQuality=[95 80 60 40 20 10 5]; c.jp2Ratio=[2 5 10 20 40 80];
c.scoreTolerance=5e-6; c.bootstrap=2000; c.bootstrapSeed=15112026; c.alpha=.05;
c.rareGroupWarning=20; c.thresholdGrid=.01:.01:.99;
c.taskType="multiclass"; c.fitMixedEffects=false; c.minRegressionPatients=30;
switch cohort
    case "octdl"
        c.dataset="OCTDL"; c.task="seven_class";
        c.classes=["AMD","DME","ERM","NO","RAO","RVO","VID"];
        c.splitSeed=1701; c.fractions=[.70 .15 .15]; c.thresholdGrid=0:.01:1;
        c.bootstrapSeed=4601; c.expectedImageCount=2064; c.rarePatientWarning=20;
        c.trainCapPerClass=Inf; c.evalCapPerClass=Inf; c.csvFile=""; c.dataRoot=c.imageRoot;
    case "kermany"
        c.dataset="Kermany_native4"; c.task="native_four_class";
        c.classes=["CNV","DME","DRUSEN","NORMAL"];
        c.splitSeed=20261115; c.fractions=[.65 .15 .20];
        c.quickTrainPerClass=32; c.quickValPerClass=12; c.quickTestPerClass=16;
    case "olives"
        c.dataset="OLIVES_replication"; c.task="five_binary_biomarkers";
        c.classes=["ir_hrf","partially_attached_vitreous_face", ...
            "fully_attached_vitreous_face","drt_me","fluid_irf"];
        c.taskType="multilabel"; c.models=["resnet18","resnet50"]; c.epochs=8;
end
if mode=="quick"
    c.models="resnet18"; c.seeds=11; c.epochs=1; c.bootstrap=100;
    c.jpegQuality=[20 10]; c.jp2Ratio=40;
    c.trainCapPerClass=20; c.evalCapPerClass=10;
end
end
