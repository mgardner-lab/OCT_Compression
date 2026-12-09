function receipts=build_publication_curves(outputDirectory)
% Re-export the original MATLAB layouts from packaged numerical inputs.
here=string(fileparts(mfilename('fullpath')));
root=fileparts(fileparts(fileparts(here)));
if nargin<1, outputDirectory=fullfile(root,'results','matlab_figures'); end
previousPath=path; restore=onCleanup(@()path(previousPath));
addpath(here,'-begin');
inputs=fullfile(root,'data','figure_inputs');
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
receipts=struct;
receipts.multiclass=build_figures_2_3(fullfile(inputs,'figure2_3.csv'),outputDirectory);
receipts.olives=build_figure_4(fullfile(inputs,'figure4.csv'),outputDirectory);
receipts.bitrate=build_mean_ci_plots(fullfile(inputs,'figure9_curve_ci.csv'), ...
    fullfile(outputDirectory,'codec_curves'));
end
