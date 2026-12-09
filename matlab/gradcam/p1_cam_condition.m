function [path,regenerated]=p1_cam_condition(A,i,l,~)
% Existing scored artifact only. Regeneration is deliberately forbidden.
path=p1_cam_verify_file(A,i,l); regenerated=false;
end
