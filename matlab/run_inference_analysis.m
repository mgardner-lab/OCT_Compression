function out=run_inference_analysis(runFolders,mode)
% Analyze newly produced canonical score files, retaining cohort separation.
if nargin<2, mode="quick"; end
setup_reproduction(); p=study_paths(false); mode=string(mode);
assert(ismember(mode,["quick","full"]));
D=struct([]);
for folder=reshape(string(runFolders),1,[])
    file=folder; if isfolder(file), file=fullfile(file,'canonical_D.mat'); end
    S=load(file,'D');
    for j=1:numel(S.D), S.D(j).Scores=double(S.D(j).Scores); end
    if isempty(D), D=S.D(:); else, D=[D;S.D(:)]; end %#ok<AGROW>
end
c=struct('mode',mode,'bootstrap',2000,'bootstrapSeed',15112026,'alpha',.05, ...
    'rareGroupWarning',20,'saveCanonical',false);
if mode=="quick", c.bootstrap=100; end
out=fullfile(p.output_root,'new_inference_analysis',mode+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out); p1_analyze(c,D,out);
fprintf('New-score analysis complete: %s\n',out);
end
