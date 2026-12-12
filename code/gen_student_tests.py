"""Task lists for the obstacle-task student test evaluations (as jobs/tasks_obst_nz_{vlm,cnn}.txt):
test tracks 10-29 in training and unseen colours, and tracks 0-29 under noise / blur / triangular blocks.
python code/gen_student_tests.py TAG ENCODER OUT_DIR > jobs/tasks_<name>.txt"""
import sys

tag, enc, out = sys.argv[1:4]
base = (f"mpc_drive.py --controller policy --policy results/distill/{tag}/policy_it2.pt --encoder {enc} "
        f"--states data/states_truerich_obst.npz")
for suf, flag, seeds in [("", "", range(10, 30)), ("_rc", " --recolour", range(10, 30)),
                         ("_noise", " --perturb noise", range(30)), ("_blur", " --perturb blur", range(30)),
                         ("_shape", " --perturb shape", range(30))]:
    for s in seeds:
        print(f"{base}{flag} --seeds {s} --out {out}/{tag}_student{suf}_s{s}.json")
