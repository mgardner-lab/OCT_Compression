function g=p1_gradcam_defaults(c)
% Fixed attribution settings. c.gradcam overrides individual fields.
g=struct;
g.maxPairsPerStratum=3; g.maxPairs=48; g.primarySeed=22;
g.primaryModel="resnet50"; g.includeOLIVES=true;
g.jpegQualities=[20 10]; g.jp2Ratios=80;
g.confidenceBinWidth=.1; g.requireTruthAndReferenceClassMatch=true;
g.seed=20261115; g.bootstrapReplicates=2000;
g.topFraction=.2; g.savedScoreTolerance=5e-6;
g.mapAbsoluteTolerance=1e-8; g.mapRelativeTolerance=1e-6;
g.runParameterRandomization=true; g.randomizationScale=.05;
g.featureLayer=""; g.reductionLayer="";
g.maxExampleFigures=8; g.overlayAlpha=.55;
g.outputRoot=fullfile(fileparts(mfilename('fullpath')),'results','gradcam');
if isfield(c,'mode') && strcmpi(string(c.mode),'quick')
    g.maxPairsPerStratum=1; g.maxPairs=4; g.bootstrapReplicates=200;
    g.maxExampleFigures=2;
end
if isfield(c,'outputRoot'), g.outputRoot=fullfile(c.outputRoot,'gradcam'); end
if isfield(c,'gradcam')
    names=fieldnames(c.gradcam);
    for i=1:numel(names), g.(names{i})=c.gradcam.(names{i}); end
end
assert(g.maxPairs>=1 && g.maxPairsPerStratum>=1);
assert(g.topFraction>0 && g.topFraction<1 && g.confidenceBinWidth>0);
end
