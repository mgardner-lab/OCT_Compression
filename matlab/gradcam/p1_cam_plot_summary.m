function p1_cam_plot_summary(S,destination)
if isempty(S), return; end
S=S(S.Metric=="RankCorrelation" & S.FinitePairs>0,:); if isempty(S), return; end
labels=S.Dataset+" | "+S.Task+" | "+S.LevelName+" | "+S.TargetRole;
labels(~S.ParameterChecksPassed)=labels(~S.ParameterChecksPassed)+" [parameter check unresolved]";
f=figure('Visible','off','Color','w','Position',[40 40 1350 max(350,35*height(S))]);
cleanup=onCleanup(@()close(f));
ax=axes(f); y=(1:height(S))';
plot(ax,S.Difference,y,'o','MarkerFaceColor',[.1 .35 .6]); hold(ax,'on');
for i=1:height(S)
    if isfinite(S.CILower(i)), plot(ax,[S.CILower(i) S.CIUpper(i)],[i i],'-','Color',[.1 .35 .6]); end
end
xline(ax,0,':'); yticks(ax,y); yticklabels(ax,labels); set(ax,'TickLabelInterpreter','none','YDir','reverse');
xlabel(ax,'Mean native-grid map rank correlation: switcher minus matched stable control');
title(ax,'Exploratory fixed-target map stability; pointwise patient-group bootstrap when estimable');
grid(ax,'on'); exportgraphics(f,destination+".png",'Resolution',180);
exportgraphics(f,destination+".pdf",'ContentType','vector');
end
