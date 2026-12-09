function receipts = build_figures_2_3(inputFile, outputDirectory)
%BUILD_FIGURES_2_3 Publication figures from frozen, saved summary estimates.
% Run: addpath('path/to/this/folder'); build_figures_2_3
% No model fitting, inference, image encoding or bootstrap is performed.
% CSV estimates and bounds are ALREADY percentages; do not multiply by 100.
root = string(fileparts(mfilename('fullpath')));
if nargin<1 || strlength(string(inputFile))==0
    inputFile=fullfile(root,'data','plot_data.csv');
end
if nargin<2 || strlength(string(outputDirectory))==0
    outputDirectory=fullfile(root,'figures');
end
inputFile=string(inputFile); outputDirectory=string(outputDirectory);
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
T=readtable(inputFile,'TextType','string','VariableNamingRule','preserve');
assert(height(T)==84 && all(isnan(T.Seed)) && all(T.NSeeds==3));
assert(all(T.ValidBootstrap==2000) && all(T.BootstrapTotal==2000));
assert(sum(T.Codec=="reference")==6 && sum(T.Codec~="reference")==78);
assert(all(T.NGroups(T.Dataset=="OCTDL")==119));
assert(all(T.NGroups(T.Dataset=="Kermany_native4")==167));

% One visual specification controls both figures.
s.width=530; s.height=470; % points; 187 x 166 mm, approximately
s.font='Arial'; s.axisFont=10; s.labelFont=10.5; s.titleFont=11;
s.legendFont=11.5; s.lineWidth=1.45; s.markerSize=4.7;
s.colors=[0 114 178;213 94 0;0 158 115]/255;
s.markers={'o','s','^'};
s.models=["resnet18","resnet50","mobilenetv2"];
s.modelLabels=["ResNet-18","ResNet-50","MobileNetV2"];
s.datasets=["OCTDL","Kermany_native4"];
s.datasetLabels=["OCTDL","Kermany"];
s.codecs=["jpeg","jp2"]; s.codecLabels=["JPEG","JPEG2000"];
s.axesPositions=[56 258 209 140;307 258 209 140;56 64 209 140;307 64 209 140];
receipts=cell(2,1);
for whichFigure=2:3
    f=figure('Visible','off','Color','white','Units','points', ...
        'Position',[20 20 s.width s.height],'Renderer','painters', ...
        'InvertHardcopy','off');
    axesHandles=gobjects(4,1); curveCount=0; pointCount=0; ciPointCount=0;
    for row=1:2
        for col=1:2
            panel=(row-1)*2+col;
            ax=axes(f,'Units','points','Position',s.axesPositions(panel,:), ...
                'FontName',s.font,'FontSize',s.axisFont,'LineWidth',.65, ...
                'TickDir','out','TickLength',[.013 .013],'Box','off', ...
                'XGrid','off','YGrid','on','GridColor',[.72 .77 .82], ...
                'GridAlpha',.35,'Layer','bottom','XColor',[.15 .15 .15], ...
                'YColor',[.15 .15 .15],'PositionConstraint','innerposition');
            axesHandles(panel)=ax; hold(ax,'on');
            ylim(ax,[0 100]); yticks(ax,0:20:100);
            if col==1
                ax.XDir='reverse'; xlim(ax,[0 100]);
                xticks(ax,[5 10 20 40 60 80 95]);
                xlabel(ax,'JPEG quality (Q)','FontName',s.font, ...
                    'FontSize',s.labelFont,'Interpreter','none');
            else
                ax.XScale='log'; xlim(ax,[1.8 90]);
                xticks(ax,[2 5 10 20 40 80]);
                xticklabels(ax,["2","5","10","20","40","80"]);
                ax.XMinorTick='off'; ax.XMinorGrid='off';
                xlabel(ax,'JPEG2000 nominal ratio (CR; log scale)', ...
                    'FontName',s.font,'FontSize',s.labelFont,'Interpreter','none');
            end
            htitle=title(ax,"("+string(char(96+panel))+") "+s.datasetLabels(row)+ ...
                " - "+s.codecLabels(col),'FontName',s.font,'FontSize',s.titleFont, ...
                'FontWeight','bold','Interpreter','none','HorizontalAlignment','left');
            htitle.Units='normalized'; htitle.Position=[0 1.055 0];

            % Keep all confidence bars beneath all curves. No horizontal
            % displacement or change to the nominal compression settings.
            curves=struct('x',{},'y',{},'lo',{},'hi',{},'model',{},'endpoint',{});
            for m=1:3
                z=T(T.Dataset==s.datasets(row) & T.Codec==s.codecs(col) & T.Model==s.models(m),:);
                if col==1
                    assert(height(z)==7 && isequal(sort(z.Setting)',[5 10 20 40 60 80 95]));
                    z=sortrows(z,'Setting','descend');
                else
                    assert(height(z)==6 && isequal(sort(z.Setting)',[2 5 10 20 40 80]));
                    z=sortrows(z,'Setting','ascend');
                end
                if whichFigure==2
                    fields={{'AccuracyPct','AccuracyLowerPct','AccuracyUpperPct'}, ...
                        {'SwitchRatePct','SwitchLowerPct','SwitchUpperPct'}};
                else
                    fields={{'GroupAnySwitchPct','GroupLowerPct','GroupUpperPct'}};
                end
                for e=1:numel(fields)
                    names=fields{e}; y=z.(names{1}); lo=z.(names{2}); hi=z.(names{3});
                    assert(all(isfinite([y;lo;hi])) && all(lo<=y+1e-10) && all(y<=hi+1e-10));
                    assert(all(lo>=0) && all(hi<=100));
                    curves(end+1)=struct('x',z.Setting,'y',y,'lo',lo,'hi',hi, ...
                        'model',m,'endpoint',e); %#ok<AGROW>
                end
            end
            for k=1:numel(curves)
                q=curves(k); pale=.52*s.colors(q.model,:)+.48;
                eb=errorbar(ax,q.x,q.y,q.y-q.lo,q.hi-q.y, ...
                    'LineStyle','none','Marker','none','Color',pale, ...
                    'LineWidth',.60,'CapSize',2.6,'HandleVisibility','off', ...
                    'Tag',"ci|"+s.models(q.model)+"|"+string(q.endpoint));
                assert(max(abs(eb.YData(:)-eb.YNegativeDelta(:)-q.lo))<1e-12);
                assert(max(abs(eb.YData(:)+eb.YPositiveDelta(:)-q.hi))<1e-12);
                ciPointCount=ciPointCount+numel(q.y);
            end
            for k=1:numel(curves)
                q=curves(k); color=s.colors(q.model,:);
                if whichFigure==2 && q.endpoint==2
                    style='--'; face='white';
                else
                    style='-'; face=color;
                end
                h=plot(ax,q.x,q.y,'Color',color,'LineStyle',style, ...
                    'Marker',s.markers{q.model},'MarkerSize',s.markerSize, ...
                    'MarkerFaceColor',face,'MarkerEdgeColor',color, ...
                    'LineWidth',s.lineWidth, ...
                    'Tag',"data|"+s.datasets(row)+"|"+s.codecs(col)+ ...
                    "|"+s.models(q.model)+"|"+string(q.endpoint));
                assert(isequal(h.XData(:),q.x(:)) && isequal(h.YData(:),q.y(:)));
                pointCount=pointCount+numel(q.y); curveCount=curveCount+1;
            end
        end
    end
    % Separate legend rows preserve a clear distinction between architecture
    % identity (color + marker) and endpoint (line style + marker fill).
    lgax=axes(f,'Visible','off','Units','points','Position',[0 0 s.width s.height]);
    hold(lgax,'on'); hp=gobjects(3,1);
    for m=1:3
        hp(m)=plot(lgax,nan,nan,'Color',s.colors(m,:),'LineStyle','-', ...
            'Marker',s.markers{m},'MarkerFaceColor',s.colors(m,:), ...
            'MarkerSize',s.markerSize+0.5,'LineWidth',1.8);
    end
    lg=legend(lgax,hp,s.modelLabels,'Orientation','horizontal','NumColumns',3, ...
        'FontName',s.font,'FontSize',s.legendFont,'Interpreter','none', ...
        'Box','off','AutoUpdate','off');
    lg.ItemTokenSize=[24 12]; lg.Units='points'; lg.Position=[100 444 352 22];
    if whichFigure==2
        egax=axes(f,'Visible','off','Units','points','Position',[0 0 s.width s.height]);
        hold(egax,'on'); gray=[.22 .22 .22];
        ep(1)=plot(egax,nan,nan,'-o','Color',gray,'MarkerFaceColor',gray, ...
            'MarkerSize',s.markerSize,'LineWidth',s.lineWidth);
        ep(2)=plot(egax,nan,nan,'--o','Color',gray,'MarkerFaceColor','white', ...
            'MarkerSize',s.markerSize,'LineWidth',s.lineWidth);
        elg=legend(egax,ep,["Accuracy","Scans switched"],'Orientation','horizontal', ...
            'NumColumns',2,'FontName',s.font,'FontSize',10.5,'Box','off', ...
            'Interpreter','none','AutoUpdate','off');
        elg.ItemTokenSize=[24 12]; elg.Units='points'; elg.Position=[159 421 237 20];
    end
    labelax=axes(f,'Visible','off','Units','points','Position',[0 0 s.width s.height], ...
        'XLim',[0 s.width],'YLim',[0 s.height],'Color','none');
    if whichFigure==2
        sharedY='Accuracy or scans switched (%)';
        base='figure2_accuracy_scan_switching'; expectedCurves=24; expectedPoints=156;
    else
        sharedY=['Linked groups with ' char(8805) '1 switched scan (%)'];
        base='figure3_linked_group_switching'; expectedCurves=12; expectedPoints=78;
    end
    text(labelax,12.5,231,sharedY,'Rotation',90,'HorizontalAlignment','center', ...
        'VerticalAlignment','middle','FontName',s.font,'FontSize',s.labelFont, ...
        'Interpreter','none','Color',[.1 .1 .1],'Tag','shared_y_label');
    text(labelax,286,11,['Increasing compression strength ' char(8594)], ...
        'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'FontName',s.font,'FontSize',10.5,'Interpreter','none', ...
        'Color',[.15 .15 .15],'Tag','compression_direction');
    assert(curveCount==expectedCurves && pointCount==expectedPoints && ciPointCount==expectedPoints);
    drawnow;
    % Export at a fixed physical size. FIG preserves editable MATLAB objects.
    prefix=fullfile(outputDirectory,base);
    savefig(f,prefix+".fig");
    exportgraphics(f,prefix+".png",'Resolution',600,'BackgroundColor','white','Padding','figure');
    exportgraphics(f,prefix+".pdf",'ContentType','vector','BackgroundColor','white','Padding','figure');
    print(f,char(prefix+".svg"),'-dsvg');
    receipt=struct('state',"passed",'figure',whichFigure,'MATLAB',string(version), ...
        'dataCurves',curveCount,'plottedEstimatesChecked',pointCount, ...
        'confidenceIntervalsChecked',ciPointCount,'maximumLineDataDifference',0, ...
        'sourceCSV_SHA256',fileSHA256(inputFile),'PNG_DPI',600, ...
        'widthPoints',s.width,'heightPoints',s.height,'commonYLimits',[0 100], ...
        'architectureMarkers',string(s.markers),'architectureColors',s.colors, ...
        'axesPositionsPoints',s.axesPositions,'newTraining',false, ...
        'newInference',false,'newBootstrap',false,'CI', ...
        "Unchanged pointwise 95% linked-group bootstrap intervals, 2000 draws");
    receipts{whichFigure-1}=receipt;
    writeJSON(fullfile(outputDirectory,base+"_receipt.json"),receipt);
    close(f);
    fprintf('Figure %d exported: %d curves, %d estimates and intervals verified against source.\n', ...
        whichFigure,curveCount,pointCount);
end
save(fullfile(outputDirectory,'plot_data_and_style.mat'),'T','s','receipts','-v7');
end

function writeJSON(path,value)
fid=fopen(path,'w'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(value,'PrettyPrint',true));
end

function hex=fileSHA256(path)
fid=fopen(path,'rb'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
md=java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    bytes=fread(fid,1048576,'*uint8'); if ~isempty(bytes), md.update(bytes); end
end
digest=typecast(md.digest(),'uint8'); hex=lower(join(string(dec2hex(digest,2)),""));
end
