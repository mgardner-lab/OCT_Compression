function p1_cam_plot_pair(C,P,g,destination)
% Common maximum across both images, roles and targets in this matched pair.
nt=numel(C{1}.targets); maximum=0;
for r=1:2
    for t=1:nt
        for j=1:2, maximum=max(maximum,max(max(C{r}.maps{t,j},0),[],'all')); end
    end
end
f=figure('Visible','off','Color','w','Position',[40 40 1450 350*(nt+1)]);
cleanup=onCleanup(@()close(f));
layout=tiledlayout(f,nt+1,4,'TileSpacing','compact','Padding','compact');
title(layout,[P.Dataset+" | "+P.Task+" | "+P.LevelName+" | pair "+P.PairID; ...
    "Fixed logit targets; one shared positive-map maximum; Grad-CAM is model attribution"], ...
    'Interpreter','none');
for r=1:2
    for j=1:2
        column=(r-1)*2+j;
        if j==1, imageData=C{r}.referenceImage; prediction=C{r}.referencePrediction; name="Reference";
        else, imageData=C{r}.compressedImage; prediction=C{r}.compressedPrediction; name=P.LevelName; end
        if size(imageData,3)==1, imageData=repmat(imageData,1,1,3); end
        ax=nexttile(layout,column); image(ax,imageData); colormap(ax,gray(256)); axis(ax,'image'); axis(ax,'off');
        title(ax,[C{r}.role+" | "+name; C{r}.id; "prediction: "+prediction],'Interpreter','none');
        for t=1:nt
            ax=nexttile(layout,t*4+column); image(ax,imageData); hold(ax,'on');
            M=imresize(max(C{r}.maps{t,j},0),[size(imageData,1) size(imageData,2)],'bilinear');
            M=min(M/max(maximum,eps),1); h=imagesc(ax,M,[0 1]); h.AlphaData=g.overlayAlpha*M;
            colormap(ax,turbo(256)); clim(ax,[0 1]); axis(ax,'image'); axis(ax,'off');
            title(ax,"Target: "+C{r}.targetNames(t),'Interpreter','none');
        end
    end
end
exportgraphics(f,destination+".png",'Resolution',180);
exportgraphics(f,destination+".pdf",'ContentType','vector');
savefig(f,destination+".fig");
end
