function P=p1_cam_select(D,g)
% Deterministic index selection from saved outcomes; no model inference.
% One switcher/control pair per selected condition; controls are unique within
% each cohort/condition and cannot share a linked group with their switcher.
P=table; pair=0;
for d=1:numel(D)
    A=D(d); olive=startsWith(string(A.Dataset),"OLIVES",'IgnoreCase',true);
    if ~contains(lower(string(A.Model)),lower(g.primaryModel)) || A.Seed~=g.primarySeed
        continue;
    end
    if olive && ~g.includeOLIVES, continue; end
    [reference,confidence]=predictions(A,1); T=A.Images;
    assert(numel(reference)==height(T));
    for l=2:height(A.Levels)
        codec=lower(string(A.Levels.Codec(l))); setting=double(A.Levels.Setting(l));
        selected=(contains(codec,'jpeg') && ~contains(codec,'2000') && ismember(setting,g.jpegQualities)) || ...
            ((contains(codec,'jp2') || contains(codec,'jpeg2000')) && ismember(setting,g.jp2Ratios));
        if isfield(g,'levelNames') && ~isempty(g.levelNames)
            selected=ismember(string(A.Levels.Name(l)),string(g.levelNames));
        end
        if ~selected, continue; end
        compressed=predictions(A,l); switcher=find(reference~=compressed); stable=find(reference==compressed);
        % Order by disease and directional transition, then deterministic ID.
        key=string(T.Truth(switcher))+"|"+reference(switcher)+">"+compressed(switcher);
        [strata,~,si]=unique(key,'sorted'); used=false(height(T),1);
        for s=1:numel(strata)
            rows=switcher(si==s); [~,ord]=sort(string(T.ImageID(rows))); rows=rows(ord);
            % Evenly spaced selections avoid always taking the first case.
            count=min(numel(rows),g.maxPairsPerStratum);
            rows=rows(unique(round(linspace(1,numel(rows),count))));
            for i=reshape(rows,1,[])
                candidate=stable(~used(stable) & string(T.GroupID(stable))~=string(T.GroupID(i)));
                if ismember('PixelHash',T.Properties.VariableNames) && strlength(string(T.PixelHash(i)))>0
                    candidate=candidate(string(T.PixelHash(candidate))~=string(T.PixelHash(i)));
                end
                exact=string(T.Truth(candidate))==string(T.Truth(i)) & reference(candidate)==reference(i);
                candidate=candidate(exact); fallback="same_truth_reference_nearest_confidence";
                if isempty(candidate)
                    chosen=0; fallback="unmatched_no_same_truth_reference_control";
                else
                    bin=floor(confidence/g.confidenceBinWidth);
                    sameBin=candidate(bin(candidate)==bin(i));
                    if ~isempty(sameBin), candidate=sameBin; fallback="same_truth_reference_confidence_bin"; end
                    diff=abs(confidence(candidate)-confidence(i));
                    rank=table(diff,string(T.ImageID(candidate)),candidate, ...
                        'VariableNames',{'Difference','ImageID','CandidateRowIndex'});
                    rank=sortrows(rank,{'Difference','ImageID'}); chosen=rank.CandidateRowIndex(1); used(chosen)=true;
                end
                pair=pair+1; controlID=""; controlGroup=""; controlConfidence=NaN;
                if chosen>0
                    controlID=string(T.ImageID(chosen)); controlGroup=string(T.GroupID(chosen));
                    controlConfidence=confidence(chosen);
                end
                R=table(pair,d,i,chosen,l,string(A.Dataset),string(A.Task),string(A.Model),double(A.Seed), ...
                    string(A.Levels.Name(l)),codec,setting,string(T.ImageID(i)),controlID, ...
                    string(T.GroupID(i)),controlGroup,string(T.Truth(i)),reference(i),compressed(i), ...
                    confidence(i),controlConfidence,fallback,chosen>0, ...
                    'VariableNames',{'PairID','CohortIndex','SwitcherRow','ControlRow','Level', ...
                    'Dataset','Task','Model','Seed','LevelName','Codec','Setting','SwitcherID','ControlID', ...
                    'SwitcherGroup','ControlGroup','Truth','SourceClass','DestinationClass', ...
                    'SwitcherReferenceConfidence','ControlReferenceConfidence','MatchRule','Matched'});
                P=[P;R]; %#ok<AGROW>
            end
        end
    end
end
% Hierarchical round-robin prevents the first dataset, biomarker or severity
% from consuming the capped budget. Rotate the first directional stratum
% across severities to improve directional coverage with a small budget.
if ~isempty(P)
    datasets=unique(P.Dataset,'stable'); take=[]; position=zeros(numel(datasets),1);
    candidates=cell(numel(datasets),1);
    for j=1:numel(datasets)
        rows=find(P.Dataset==datasets(j)); task=P.Task(rows)+"|"+P.Model(rows)+"|"+P.Seed(rows);
        tasks=unique(task,'stable'); taskLists=cell(numel(tasks),1);
        for t=1:numel(tasks)
            tr=rows(task==tasks(t)); condition=P.Codec(tr)+"|"+P.Setting(tr);
            conditions=unique(condition,'stable'); conditionLists=cell(numel(conditions),1);
            for v=1:numel(conditions)
                cr=tr(condition==conditions(v)); direction=P.Truth(cr)+"|"+P.SourceClass(cr)+">"+P.DestinationClass(cr);
                directions=unique(direction,'stable'); directions=circshift(directions,-mod(v-1,numel(directions)));
                directionLists=cell(numel(directions),1);
                for h=1:numel(directions), directionLists{h}=cr(direction==directions(h)); end
                conditionLists{v}=interleave(directionLists);
            end
            taskLists{t}=interleave(conditionLists);
        end
        candidates{j}=interleave(taskLists);
    end
    budget=min(height(P),g.maxPairs);
    while numel(take)<budget
        for j=1:numel(datasets)
            position(j)=position(j)+1;
            if position(j)<=numel(candidates{j})
                take(end+1)=candidates{j}(position(j)); %#ok<AGROW>
                if numel(take)==budget, break; end
            end
        end
    end
    P=P(take,:); P.PairID=(1:height(P))';
end
end

function order=interleave(lists)
order=[]; position=zeros(numel(lists),1); total=sum(cellfun(@numel,lists));
while numel(order)<total
    for i=1:numel(lists)
        position(i)=position(i)+1;
        if position(i)<=numel(lists{i}), order(end+1)=lists{i}(position(i)); end %#ok<AGROW>
    end
end
order=order(:);
end

function [label,confidence]=predictions(A,l)
S=double(A.Scores(:,:,l)); classes=reshape(string(A.ClassNames),[],1);
if strcmpi(string(A.TaskType),'biomarker')
    index=1+double(S(:,2)>=double(A.Thresholds));
    confidence=abs(S(:,2)-double(A.Thresholds));
else
    [confidence,index]=max(S,[],2);
end
label=classes(index);
end
