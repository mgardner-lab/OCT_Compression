function [passed,status,difference,labelsAgree]=p1_cam_replay_guard(sr,sc,savedR,savedC,pr,pc,expectedR,expectedC,tolerance)
% Class agreement alone cannot pass: saved probabilities must also reproduce.
assert(isscalar(tolerance) && tolerance==5e-6,'Retained score tolerance must remain 5e-6.');
allScores=[double(sr(:));double(sc(:));double(savedR(:));double(savedC(:))];
if numel(sr)~=numel(savedR) || numel(sc)~=numel(savedC) || any(~isfinite(allScores))
    passed=false; status="excluded_replay_invalid_scores"; difference=Inf; labelsAgree=false; return;
end
difference=max(abs([double(sr(:))-double(savedR(:));double(sc(:))-double(savedC(:))]));
labelsAgree=string(pr)==string(expectedR) && string(pc)==string(expectedC);
passed=labelsAgree && difference<=tolerance;
if ~labelsAgree
    status="excluded_replay_label_mismatch";
elseif difference>tolerance
    status="excluded_replay_score_mismatch";
else
    status="passed";
end
end
