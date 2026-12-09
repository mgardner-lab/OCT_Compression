function final_gradcam_guard_test
% Synthetic guard regressions. No study image, score or model is accessed.
p1_cam_math_test;
[ok,status,diff]=p1_cam_replay_guard([.2 .8],[.7 .3],[.2 .8],[.7 .3],"b","a","b","a",5e-6);
assert(ok && status=="passed" && diff==0);
[ok,status]=p1_cam_replay_guard([.2 .8+6e-6],[.7 .3],[.2 .8],[.7 .3],"b","a","b","a",5e-6);
assert(~ok && status=="excluded_replay_score_mismatch",'Same labels must not bypass probability tolerance.');
[ok,status]=p1_cam_replay_guard([.2 .8],[.7 .3],[.2 .8],[.7 .3],"a","a","b","a",5e-6);
assert(~ok && status=="excluded_replay_label_mismatch");
[ok,status]=p1_cam_replay_guard([NaN .8],[.7 .3],[.2 .8],[.7 .3],"b","a","b","a",5e-6);
assert(~ok && status=="excluded_replay_invalid_scores");
folder=string(tempname); mkdir(folder); cleanup=onCleanup(@()rmdir(folder,'s'));
file=fullfile(folder,'synthetic.dat'); write(file,uint8([0 1 2 255]));
A=struct('Paths',file,'Images',table(file,VariableNames={'Path'}), ...
    'Rate',struct('FileSHA256',p1_hash_file(file)));
assert(p1_cam_verify_file(A,1,1)==file);
write(file,uint8([0 1 3 255])); expect(@()p1_cam_verify_file(A,1,1),'OCT:GradCAMFileHashMismatch');
delete(file); expect(@()p1_cam_condition(A,1,1,folder),'OCT:GradCAMMissingScoredFile');
assert(~isfile(file),'Missing scored image must never be regenerated.');
write(file,uint8(1)); A.Rate=struct; expect(@()p1_cam_verify_file(A,1,1),'OCT:GradCAMMissingRecordedHash');
fprintf('Strict Grad-CAM score/hash guard tests passed (synthetic only).\n');
end
function write(path,bytes)
fid=fopen(path,'wb'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid)); fwrite(fid,bytes,'uint8');
end
function expect(fun,id)
caught=false;
try
    fun();
catch ME
    caught=strcmp(ME.identifier,id);
end
assert(caught,'Expected rejection %s.',id);
end
