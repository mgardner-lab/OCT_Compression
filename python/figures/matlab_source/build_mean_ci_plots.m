function receipt=build_mean_ci_plots(inputFile,outputDirectory)
%BUILD_MEAN_CI_PLOTS Architecture-mean curves with patient-group bootstrap CIs.
% Shading shows pointwise95% CIs conditional on the fixed fitted models.
% No new training, image encoding, inference or bootstrap is run here.
root=string(fileparts(mfilename('fullpath')));
if nargin<1 || strlength(string(inputFile))==0
    inputFile=fullfile(root,'results','observed_model_mean_ci.csv');
end
if nargin<2 || strlength(string(outputDirectory))==0
    outputDirectory=fullfile(root,'plots');
end
inputFile=string(inputFile); outputDirectory=string(outputDirectory);
validation=fullfile(outputDirectory,'validation');
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
if ~isfolder(validation), mkdir(validation); end
P=readtable(inputFile,'TextType','string','VariableNamingRule','preserve');
assert(height(P)==182 && all(P.NFixedFitsPerArchitecture==3));
assert(all(P.ValidBootstrapDraws==2000) && all(P.CILevel==.95));
assert(all(isfinite(P.MeanPct+P.LowerCIPct+P.UpperCIPct)));
assert(all(P.LowerCIPct<=P.UpperCIPct) && all(P.LowerCIPct>=0) && all(P.UpperCIPct<=100));
datasets=["OCTDL","Kermany_native4","OLIVES_replication"];
dsLabels=["OCTDL: seven classes","Kermany: four classes","OLIVES"];
tasks=["drt_me","fluid_irf","fully_attached_vitreous_face","ir_hrf","partially_attached_vitreous_face"];
taskLabels=["DRT/ME","IRF","FAVF","IRHRF","PAVF"];
codecs=["jpeg","jp2"]; codecLabels=["JPEG","JPEG2000"];
colors=[0 114 178;213 94 0]/255; markers={'o','s'};
W=530; H=320; positions=[56 75 209 160;307 75 209 160];
index=table; page=0; lines=0; pointCount=0; bandPointCount=0;
for d=1:3
    theseTasks=unique(P.Task(P.Dataset==datasets(d)),'stable');
    if d==3, theseTasks=tasks; end
    for task=reshape(theseTasks,1,[])
        z=P(P.Dataset==datasets(d)&P.Task==task,:); assert(height(z)==26);
        n=z.NArchitectures(1); assert(all(z.NArchitectures==n));
        page=page+1;
        f=figure('Visible','off','Color','white','Units','points', ...
            'Position',[20 20 W H],'Renderer','painters','InvertHardcopy','off');
        for e=1:2
            ax=axes(f,'Units','points','Position',positions(e,:), ...
                'FontName','Arial','FontSize',10,'LineWidth',.65, ...
                'TickDir','out','TickLength',[.013 .013],'Box','off', ...
                'XGrid','off','YGrid','on','GridColor',[.72 .77 .82], ...
                'GridAlpha',.35,'Layer','bottom','PositionConstraint','innerposition');
            hold(ax,'on'); ax.XScale='log'; xlim(ax,[.08 6]);
            xticks(ax,[.1 .2 .4 .8 1.6 3.2]);
            xticklabels(ax,["0.1","0.2","0.4","0.8","1.6","3.2"]);
            ax.XMinorTick='off'; ax.XMinorGrid='off'; ylim(ax,[0 100]); yticks(ax,0:20:100);
            xlabel(ax,'Achieved bitrate (bits/pixel; log scale)','FontSize',10,'Interpreter','none');
            if e==1
                metric="Accuracy"; ylabel(ax,'Accuracy (%)','FontSize',10.5,'Interpreter','none');
                heading='(a) Accuracy';
            else
                metric="SwitchRate"; ylabel(ax,'Scans switched (%)','FontSize',10.5,'Interpreter','none');
                heading='(b) Scan switching';
            end
            ht=title(ax,heading,'FontSize',11,'FontWeight','bold','HorizontalAlignment','left','Interpreter','none');
            ht.Units='normalized'; ht.Position=[0 1.055 0];
            Z=cell(2,1);
            for c=1:2
                q=sortrows(z(z.Codec==codecs(c)&z.Metric==metric,:),'MeanBPP'); Z{c}=q;
                assert(height(q)==8-c && all(diff(q.MeanBPP)>0));
                ciLow=max(0,q.LowerCIPct); ciHigh=min(100,q.UpperCIPct);
                p=fill(ax,[q.MeanBPP;flipud(q.MeanBPP)], ...
                    [ciLow;flipud(ciHigh)],colors(c,:),'FaceAlpha',.18, ...
                    'EdgeColor','none','HandleVisibility','off','Tag',"ci|"+codecs(c)+"|"+metric);
                assert(isequal(p.YData(:),[ciLow;flipud(ciHigh)]));
                bandPointCount=bandPointCount+height(q);
            end
            for c=1:2
                q=Z{c};
                h=plot(ax,q.MeanBPP,q.MeanPct,'LineStyle','-','Color',colors(c,:), ...
                    'LineWidth',1.7,'Marker',markers{c},'MarkerSize',4.8, ...
                    'MarkerFaceColor',colors(c,:),'MarkerEdgeColor',colors(c,:), ...
                    'Clipping','off','Tag',"mean|"+codecs(c)+"|"+metric);
                assert(isequal(h.XData(:),q.MeanBPP(:)) && isequal(h.YData(:),q.MeanPct(:)));
                lines=lines+1; pointCount=pointCount+height(q);
            end
        end
        la=axes(f,'Visible','off','Color','none','Units','points','Position',[0 0 W H], ...
            'XLim',[0 W],'YLim',[0 H]); hold(la,'on'); hp=gobjects(2,1);
        for c=1:2
            hp(c)=plot(la,nan,nan,'-','Color',colors(c,:),'Marker',markers{c}, ...
                'LineWidth',1.8,'MarkerSize',5.1,'MarkerFaceColor',colors(c,:));
        end
        lg=legend(la,hp,codecLabels,'Orientation','horizontal','NumColumns',2, ...
            'FontName','Arial','FontSize',12,'Box','off','AutoUpdate','off','Interpreter','none');
        lg.ItemTokenSize=[26 12]; lg.Units='points'; lg.Position=[186 258 218 22];
        heading=dsLabels(d); if d==3, heading="OLIVES: "+taskLabels(tasks==task); end
        text(la,W/2,309,heading,'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontName','Arial','FontSize',12,'FontWeight','bold','Interpreter','none');
        subtitle=string(n)+" architectures; shading = pointwise 95% bootstrap CI";
        text(la,W/2,291,subtitle,'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontName','Arial','FontSize',9.5,'Interpreter','none');
        text(la,286,14,'Lower bitrate indicates stronger compression', ...
            'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontName','Arial','FontSize',9.5,'Interpreter','none');
        stem=lower(datasets(d))+"__"+task+"__model_mean_ci"; drawnow;
        savefig(f,fullfile(outputDirectory,stem+".fig"));
        exportgraphics(f,fullfile(outputDirectory,stem+".png"),'Resolution',600, ...
            'BackgroundColor','white','Padding','figure');
        exportgraphics(f,fullfile(validation,stem+".pdf"),'ContentType','vector', ...
            'BackgroundColor','white','Padding','figure');
        close(f);
        index=[index;table(page,datasets(d),task,stem,n,z.NImages(1),z.NGroups(1), ...
            'VariableNames',{'AtlasPage','Dataset','Task','Stem','NArchitectures','NImages','NGroups'})]; %#ok<AGROW>
        fprintf('Mean/CI plot %d: %s\n',page,heading);
    end
end
assert(page==7 && lines==28 && pointCount==182 && bandPointCount==182);
writetable(index,fullfile(outputDirectory,'plot_index.csv'));
receipt=struct('State',"passed",'MATLAB',string(version),'Figures',7,'DataCurves',28, ...
    'MeanValuesExactlyMatched',pointCount,'CIPairsExactlyMatched',bandPointCount, ...
    'MaximumLineDataDifference',0,'PNG_DPI',600,'NewInference',false, ...
    'CIShading',true,'Shading',"Pointwise95% linked-group bootstrap CIs conditional on fixed models", ...
    'DisplayOnlyClipping',"Pointwise percentile CI bands on0-100% outcome axes");
fid=fopen(fullfile(validation,'matlab_export_receipt.json'),'w'); assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',jsonencode(receipt,'PrettyPrint',true)); %#ok<NASGU>
save(fullfile(outputDirectory,'plotted_data.mat'),'P','index','receipt','-v7');
end
