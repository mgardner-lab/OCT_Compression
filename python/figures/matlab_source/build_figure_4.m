function receipts=build_figure_4(inputFile,outputDirectory)
%BUILD_FIGURE_4 Redraw saved OLIVES group-any-switch estimates and intervals.
% Run from this folder: build_figure_4
% Does not fit models, infer predictions, encode images or bootstrap data.
% The source CSV already expresses estimates and bounds as percentages.
root=string(fileparts(mfilename('fullpath')));
if nargin<1 || strlength(string(inputFile))==0
    inputFile=fullfile(root,'data','plot_data.csv');
end
if nargin<2 || strlength(string(outputDirectory))==0
    outputDirectory=fullfile(root,'figures');
end
inputFile=string(inputFile); outputDirectory=string(outputDirectory);
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
validationDirectory=fullfile(outputDirectory,'validation');
if ~isfolder(validationDirectory), mkdir(validationDirectory); end
T=readtable(inputFile,'TextType','string','VariableNamingRule','preserve');
if ~isnumeric(T.Seed), T.Seed=str2double(string(T.Seed)); end
assert(height(T)==140 && all(isnan(T.Seed)) && all(T.NSeeds==3));
assert(all(T.Dataset=="OLIVES_replication"));
assert(all(T.NGroups==13) && all(T.NPatients==13) && all(T.NImages==1372));
assert(all(T.ValidBootstrap==2000) && all(T.BootstrapTotal==2000));
assert(sum(T.Codec=="reference")==10 && sum(T.Codec~="reference")==130);
assert(all(T.GroupAnySwitchPct(T.Codec=="reference")==0));

% Figure size, axes, typography and axis wording match revised Figure 3.
s.width=530; s.height=470;
s.axesPositions=[56 258 209 140;307 258 209 140;56 64 209 140;307 64 209 140];
s.font='Arial'; s.axisFont=10; s.labelFont=10.5; s.titleFont=11;
s.legendFont=11.5; s.lineWidth=1.45;
s.models=["resnet18","resnet50"]; s.modelLabels=["ResNet-18","ResNet-50"];
s.tasks=["drt_me","fluid_irf","fully_attached_vitreous_face", ...
    "ir_hrf","partially_attached_vitreous_face"];
s.taskLabels=["DRT/ME","IRF","FAVF","IRHRF","PAVF"];
s.taskNames=["Diffuse retinal thickening / macular edema","Intraretinal fluid", ...
    "Fully attached vitreous face","Intraretinal hyperreflective foci", ...
    "Partially attached vitreous face"];
s.colors=[0 114 178;213 94 0;0 158 115;170 83 149;82 82 82]/255;
s.markers={'o','s','^','d','v'};
s.markerSizes=[5.6 5.7 6.2 6.1 6.2];
s.filled=[true false true false true];
s.codecs=["jpeg","jp2"]; s.codecLabels=["JPEG","JPEG2000"];
s.sourceCSV_SHA256=fileSHA256(inputFile);

receipts=cell(2,1);
for variant=1:2
    if variant==1
        colors=s.colors; prefix=fullfile(outputDirectory,'figure4_olives_biomarkers');
        variantName="color";
    else
        % Standard luminance conversion for a separate grayscale proof.
        % This changes display colors only; estimates/settings stay fixed.
        gray=s.colors*[.2126;.7152;.0722]; colors=repmat(gray,1,3);
        prefix=fullfile(validationDirectory,'figure4_grayscale_proof');
        variantName="grayscale_proof";
    end
    f=figure('Visible','off','Color','white','Units','points', ...
        'Position',[20 20 s.width s.height],'Renderer','painters', ...
        'InvertHardcopy','off');
    curveCount=0; pointCount=0; ciPointCount=0;
    for row=1:2
        for col=1:2
            panel=(row-1)*2+col;
            ax=axes(f,'Units','points','Position',s.axesPositions(panel,:), ...
                'FontName',s.font,'FontSize',s.axisFont,'LineWidth',.65, ...
                'TickDir','out','TickLength',[.013 .013],'Box','off', ...
                'XGrid','off','YGrid','on','GridColor',[.72 .77 .82], ...
                'GridAlpha',.35,'Layer','bottom','XColor',[.15 .15 .15], ...
                'YColor',[.15 .15 .15],'PositionConstraint','innerposition');
            hold(ax,'on'); ylim(ax,[0 100]); yticks(ax,0:20:100);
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
            ht=title(ax,"("+string(char(96+panel))+") "+s.modelLabels(row)+ ...
                " - "+s.codecLabels(col),'FontName',s.font,'FontSize',s.titleFont, ...
                'FontWeight','bold','Interpreter','none','HorizontalAlignment','left');
            ht.Units='normalized'; ht.Position=[0 1.055 0];
            Z=cell(5,1);
            % All uncertainty bars are behind every trajectory. No x jitter,
            % smoothing, interpolation or interval recalculation is used.
            for b=1:5
                z=T(T.Model==s.models(row) & T.Codec==s.codecs(col) & T.Task==s.tasks(b),:);
                if col==1
                    assert(height(z)==7 && isequal(sort(z.Setting)',[5 10 20 40 60 80 95]));
                    z=sortrows(z,'Setting','descend');
                else
                    assert(height(z)==6 && isequal(sort(z.Setting)',[2 5 10 20 40 80]));
                    z=sortrows(z,'Setting','ascend');
                end
                Z{b}=z; y=z.GroupAnySwitchPct; lo=z.GroupLowerPct; hi=z.GroupUpperPct;
                assert(all(isfinite([y;lo;hi])) && all(lo<=y+1e-10) && all(y<=hi+1e-10));
                assert(all(lo>=0) && all(hi<=100));
                eb=errorbar(ax,z.Setting,y,y-lo,hi-y,'LineStyle','none', ...
                    'Marker','none','Color',.42*colors(b,:)+.58, ...
                    'LineWidth',.55,'CapSize',2.5,'HandleVisibility','off', ...
                    'Tag',"ci|"+s.tasks(b));
                assert(max(abs(eb.YData(:)-eb.YNegativeDelta(:)-lo))<1e-12);
                assert(max(abs(eb.YData(:)+eb.YPositiveDelta(:)-hi))<1e-12);
                ciPointCount=ciPointCount+height(z);
            end
            for b=1:5
                z=Z{b}; face=colors(b,:); if ~s.filled(b), face=[1 1 1]; end
                % Unclipped marker outlines remain identifiable at exactly
                % 100%, while the data scale and the estimates remain 0-100%.
                h=plot(ax,z.Setting,z.GroupAnySwitchPct,'LineStyle','-', ...
                    'Color',colors(b,:),'LineWidth',s.lineWidth, ...
                    'Marker',s.markers{b},'MarkerSize',s.markerSizes(b), ...
                    'MarkerFaceColor',face,'MarkerEdgeColor',colors(b,:), ...
                    'Clipping','off','Tag',"data|"+s.models(row)+"|"+s.codecs(col)+"|"+s.tasks(b));
                assert(isequal(h.XData(:),z.Setting(:)) && isequal(h.YData(:),z.GroupAnySwitchPct(:)));
                curveCount=curveCount+1; pointCount=pointCount+height(z);
            end
    	end
    end
    la=axes(f,'Visible','off','Color','none','Units','points', ...
        'Position',[0 0 s.width s.height],'XLim',[0 s.width],'YLim',[0 s.height]);
    hold(la,'on'); proxies=gobjects(5,1);
    for b=1:5
        face=colors(b,:); if ~s.filled(b), face=[1 1 1]; end
        proxies(b)=plot(la,nan,nan,'LineStyle','-','Color',colors(b,:), ...
            'LineWidth',1.6,'Marker',s.markers{b},'MarkerSize',s.markerSizes(b)+.3, ...
            'MarkerFaceColor',face,'MarkerEdgeColor',colors(b,:));
    end
    lg=legend(la,proxies,s.taskLabels,'Orientation','horizontal','NumColumns',5, ...
        'FontName',s.font,'FontSize',s.legendFont,'Interpreter','none', ...
        'Box','off','AutoUpdate','off');
    lg.ItemTokenSize=[23 12]; lg.Units='points'; lg.Position=[68 431 444 24];
    text(la,289,460,'Biomarker','HorizontalAlignment','center', ...
        'VerticalAlignment','middle','FontName',s.font,'FontSize',10.5, ...
        'FontWeight','bold','Interpreter','none');
    text(la,12.5,231,['Linked groups with ' char(8805) '1 switched scan (%)'], ...
        'Rotation',90,'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'FontName',s.font,'FontSize',s.labelFont,'Interpreter','none', ...
        'Color',[.1 .1 .1],'Tag','shared_y_label');
    text(la,286,11,['Increasing compression strength ' char(8594)], ...
        'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'FontName',s.font,'FontSize',10.5,'Interpreter','none', ...
        'Color',[.15 .15 .15],'Tag','compression_direction');
    assert(curveCount==20 && pointCount==130 && ciPointCount==130);
    drawnow;
    exportgraphics(f,prefix+".png",'Resolution',600,'BackgroundColor','white','Padding','figure');
    exportgraphics(f,prefix+".pdf",'ContentType','vector','BackgroundColor','white','Padding','figure');
    if variant==1
        savefig(f,prefix+".fig"); print(f,char(prefix+".svg"),'-dsvg');
    end
    receipt=struct('state',"passed",'figure',4,'variant',variantName, ...
        'MATLAB',string(version),'dataCurves',curveCount, ...
        'plottedEstimatesChecked',pointCount,'confidenceIntervalsChecked',ciPointCount, ...
        'maximumLineDataDifference',0,'sourceCSV_SHA256',s.sourceCSV_SHA256, ...
        'PNG_DPI',600,'commonYLimits',[0 100],'axesPositionsPoints',s.axesPositions, ...
        'biomarkerMarkers',string(s.markers),'markerSizesPoints',s.markerSizes, ...
        'markerFilled',s.filled,'biomarkerColors',colors,'testScans',1372, ...
        'sharedHeldOutPatients',13,'sharedLinkedGroups',13,'fixedFitsPerCurve',3, ...
        'newTraining',false,'newInference',false,'newBootstrap',false, ...
        'CI',"Unchanged pointwise 95% linked-group bootstrap intervals, 2000 draws");
    receipts{variant}=receipt;
    writeJSON(prefix+"_receipt.json",receipt); close(f);
    fprintf('Figure 4 %s exported: 20 curves, 130 estimates and intervals verified.\n',variantName);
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
