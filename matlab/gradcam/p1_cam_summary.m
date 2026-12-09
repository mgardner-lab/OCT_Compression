function [S,Q]=p1_cam_summary(R,P,g)
% Exploratory CIs conditional on the deterministically selected matched sample.
% Resample linked patient groups jointly across both arms. All images of a
% drawn group receive its multiplicity, including repeated matched controls.
% Within-image reference/compressed map metrics are always kept together.
Q=table; S=table; R=R(R.RowStatus=="ok" & R.ControlsPassed,:);
metrics=["RankCorrelation","TopOverlap","DistributionTV","DistributionJS","RawRelativeL1"];
for p=reshape(unique(R.PairID),1,[])
    targets=unique(R.TargetRole(R.PairID==p),'stable');
    for t=reshape(targets,1,[])
        a=R(R.PairID==p & R.TargetRole==t & R.Role=="switcher",:);
        b=R(R.PairID==p & R.TargetRole==t & R.Role=="stable_control",:);
        if height(a)~=1 || height(b)~=1, continue; end
        ix=find(P.PairID==p); assert(isscalar(ix));
        for metric=metrics
            q=a(:,{'PairID','Dataset','Task','Model','Seed','LevelName','Truth','SourceClass','DestinationClass','TargetRole','TargetClass'});
            q.SwitcherGroup=P.SwitcherGroup(ix); q.ControlGroup=P.ControlGroup(ix);
            q.MatchRule=P.MatchRule(ix); q.Metric=metric;
            q.ParameterRandomizationPassed=a.ParameterRandomizationPassed && b.ParameterRandomizationPassed;
            q.ParameterRandomizationStatus=a.ParameterRandomizationStatus;
            q.SwitcherValue=a.(metric); q.ControlValue=b.(metric);
            q.PairedDifference=q.SwitcherValue-q.ControlValue;
            q.SwitcherZero=a.ReferenceZero || a.CompressedZero;
            q.ControlZero=b.ReferenceZero || b.CompressedZero;
            Q=[Q;q]; %#ok<AGROW>
        end
    end
end
if isempty(Q), return; end
old=rng; cleanup=onCleanup(@()rng(old));
rng(g.seed,'twister');
groupKey=unique([Q.Dataset+"|"+Q.SwitcherGroup; Q.Dataset+"|"+Q.ControlGroup]);
n=numel(groupKey); weights=zeros(n,g.bootstrapReplicates);
datasets=unique(Q.Dataset,'stable');
for d=reshape(datasets,1,[])
    ix=find(startsWith(groupKey,d+"|")); count=numel(ix);
    for b=1:g.bootstrapReplicates
        weights(ix,b)=accumarray(randi(count,count,1),1,[count 1]);
    end
end
key=Q.Dataset+"|"+Q.Task+"|"+Q.Model+"|"+Q.Seed+"|"+Q.LevelName+"|"+Q.TargetRole+"|"+Q.Metric;
[keys,~,ki]=unique(key,'sorted');
for k=1:numel(keys)
    allRows=Q(ki==k,:); rows=allRows(isfinite(allRows.SwitcherValue) & isfinite(allRows.ControlValue),:);
    s=allRows(1,{'Dataset','Task','Model','Seed','LevelName','TargetRole','Metric'});
    s.SelectedPairs=height(allRows); s.FinitePairs=height(rows);
    s.SwitcherZeroMapPairs=sum(allRows.SwitcherZero); s.ControlZeroMapPairs=sum(allRows.ControlZero);
    s.ParameterChecksPassed=all(allRows.ParameterRandomizationPassed);
    s.LinkedGroups=0; s.SwitcherMean=NaN; s.ControlMean=NaN; s.Difference=NaN;
    s.CILower=NaN; s.CIUpper=NaN; s.ValidBootstrapDraws=0;
    s.CIStatus="no_finite_paired_metrics";
    if ~isempty(rows)
        [~,is]=ismember(rows.Dataset+"|"+rows.SwitcherGroup,groupKey);
        [~,ic]=ismember(rows.Dataset+"|"+rows.ControlGroup,groupKey);
        s.LinkedGroups=numel(unique([is;ic]));
        s.SwitcherMean=mean(rows.SwitcherValue); s.ControlMean=mean(rows.ControlValue);
        s.Difference=mean(rows.PairedDifference);
        if s.LinkedGroups<5
            s.CIStatus="fewer_than_5_groups_descriptive_only";
        else
            ws=weights(is,:); wc=weights(ic,:);
            ds=sum(ws,1); dc=sum(wc,1); valid=ds>0 & dc>0;
            delta=(rows.SwitcherValue'*ws(:,valid))./ds(valid) - ...
                (rows.ControlValue'*wc(:,valid))./dc(valid);
            s.ValidBootstrapDraws=numel(delta);
            if ~isempty(delta)
                s.CILower=percentile(delta,.025); s.CIUpper=percentile(delta,.975);
                s.CIStatus="pointwise_selected_sample_cluster_bootstrap";
                if s.LinkedGroups<20, s.CIStatus=s.CIStatus+"_small_group_caution"; end
            end
        end
    end
    if ~s.ParameterChecksPassed, s.CIStatus=s.CIStatus+"_parameter_check_requires_review"; end
    S=[S;s]; %#ok<AGROW>
end
end

function v=percentile(x,p)
x=sort(x(:)); h=1+(numel(x)-1)*p; lo=floor(h); hi=ceil(h);
v=x(lo)+(h-lo)*(x(hi)-x(lo));
end
