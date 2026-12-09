function p1_plot(c,R,out)
% Export static manuscript inputs; every plotted ordinate comes from CSV.
if isfield(c,'makeFigures') && ~c.makeFigures, return; end
folder=fullfile(out,'figures'); if ~isfolder(folder), mkdir(folder); end
S=R.Summary; S=S(S.Analysis=="image_weighted" & isnan(S.Seed),:);
keys=unique(S(:,{'Dataset','Task','Model'}),'rows','stable');
for j=1:height(keys)
    use=S.Dataset==keys.Dataset(j) & S.Task==keys.Task(j) & S.Model==keys.Model(j);
    T=S(use,:); tag=keys.Dataset(j)+"_"+keys.Task(j)+"_"+keys.Model(j);
    f=figure('Visible','off','Color','w','Position',[50 50 1100 800]); cleanup=onCleanup(@()close(f));
    tiledlayout(2,2,'TileSpacing','compact');
    metric=["AccuracyChange","SwitchRate","CorrectToWrong","WrongToCorrect"];
    label=["Accuracy change (percentage points)","Prediction switches (%)","Correct to wrong (%)","Wrong to correct (%)"];
    for panel=1:4
        nexttile; hold on; codecs=unique(T.Codec(T.Codec~="reference"),'stable');
        for codec=reshape(codecs,1,[])
            a=T(T.Metric==metric(panel) & T.Codec==codec,:); rate=T(T.Metric=="BPP" & T.Codec==codec,:);
            [ok,k]=ismember(a.Level,rate.Level); assert(all(ok)); x=rate.Estimate(k);
            [x,o]=sort(x); a=a(o,:);
            h=plot(x,100*a.Estimate,'-o','DisplayName',upper(codec),'LineWidth',1.2);
            for r=1:height(a)
                line([x(r) x(r)],100*[a.Lower(r) a.Upper(r)],'Color',h.Color,'HandleVisibility','off');
            end
        end
        xlabel('Achieved bits/pixel'); ylabel(label(panel)); grid on; legend('Location','best');
        if panel==1, yline(0,':','HandleVisibility','off'); end
    end
    sgtitle(strrep(tag,'_',' ')+' | seed mean, pointwise patient/group intervals');
    exportgraphics(f,fullfile(folder,tag+'_rate_endpoints.png'),'Resolution',200);
    exportgraphics(f,fullfile(folder,tag+'_rate_endpoints.pdf'),'ContentType','vector');
    clear cleanup;
    H=R.Truth; H=H(H.Dataset==keys.Dataset(j) & H.Task==keys.Task(j) & H.Model==keys.Model(j) & isnan(H.Seed) & H.Metric=="SwitchRate",:);
    for codec=reshape(unique(H.Codec(H.Codec~="reference"),'stable'),1,[])
        z=H(H.Codec==codec,:); allLevels=unique(z.Level,'sorted');
        moderate=allLevels(ceil(numel(allLevels)/2));
        if codec=="jpeg" && any(z.Setting==20), moderate=min(z.Level(z.Setting==20)); end
        if codec=="jp2" && any(z.Setting==20), moderate=min(z.Level(z.Setting==20)); end
        selected=unique([moderate;max(allLevels)],'stable');
        f=figure('Visible','off','Color','w','Position',[50 50 1100 450]); cleanup=onCleanup(@()close(f));
        tiledlayout(1,numel(selected),'TileSpacing','compact');
        for level=reshape(selected,1,[])
            a=z(z.Level==level,:); nexttile; hold on;
            for r=1:height(a)
                plot(100*[a.Lower(r),a.Upper(r)],[r r],'-','Color',[.2 .4 .65]);
                plot(100*a.Estimate(r),r,'o','MarkerFaceColor',[.2 .4 .65],'MarkerEdgeColor',[.2 .4 .65]);
            end
            yticks(1:height(a)); yticklabels(a.Truth+" (n="+string(a.NImages)+", g="+string(a.NGroups)+")");
            xlabel('Prediction switches (%)'); title(a.Name(1)); grid on;
        end
        sgtitle(strrep(tag,'_',' ')+' | truth-specific, pointwise group intervals');
        exportgraphics(f,fullfile(folder,tag+'_'+codec+'_truth_switches.png'),'Resolution',200);
        exportgraphics(f,fullfile(folder,tag+'_'+codec+'_truth_switches.pdf'),'ContentType','vector'); clear cleanup;
    end
    % Last condition in each codec is the declared severe stress-test setting.
    Q=R.Directions; Q=Q(Q.Dataset==keys.Dataset(j) & Q.Task==keys.Task(j) & Q.Model==keys.Model(j) & Q.Truth=="ALL",:);
    codecs=unique(Q.Codec(Q.Codec~="reference"),'stable');
    for codec=reshape(codecs,1,[])
        z=Q(Q.Codec==codec,:); level=max(z.Level); z=z(z.Level==level,:);
        classes=unique([z.From;z.To],'stable'); K=numel(classes); A=zeros(K); N=zeros(K);
        seeds=unique(z.Seed);
        for a=1:K
            for b=1:K
                v=z(z.From==classes(a) & z.To==classes(b),:);
                if isempty(v), continue; end
                A(a,b)=sum(v.Count)/numel(seeds); N(a,b)=mean(v.RowProportion);
            end
        end
        f=figure('Visible','off','Color','w','Position',[50 50 1000 450]); cleanup=onCleanup(@()close(f));
        tiledlayout(1,2); nexttile; imagesc(A); axis image; colorbar;
        xticks(1:K); yticks(1:K); xticklabels(classes); yticklabels(classes); xlabel('Compressed prediction'); ylabel('Reference prediction'); title('Mean switched-image counts across seeds');
        nexttile; imagesc(100*N); axis image; colorbar;
        xticks(1:K); yticks(1:K); xticklabels(classes); yticklabels(classes); xlabel('Compressed prediction'); ylabel('Reference prediction'); title('Row-conditional switch percentage');
        sgtitle(strrep(tag,'_',' ')+' | '+z.Name(1)+' (diagonal excluded)');
        exportgraphics(f,fullfile(folder,tag+'_'+codec+'_severe_directions.png'),'Resolution',200);
        exportgraphics(f,fullfile(folder,tag+'_'+codec+'_severe_directions.pdf'),'ContentType','vector'); clear cleanup;
    end
end
end
