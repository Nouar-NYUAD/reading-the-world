"""Race pending GPU jobs between the nvidia partition (A100) and the cs condo partition (H100 / H200).

Every 2 minutes: each of my jobs pending on nvidia (waiting for resources, not for a dependency) whose name this script
knows gets a copy on cs (accounts condo_cs_zaki / condo_cs_rahwan in turn, 1 GPU, same script and settings). The
original stays queued until one of the two starts:
  copy starts first     -> the original is cancelled; jobs that depended on the original now depend on the copy;
  original starts first -> the copy is cancelled.
State: jobs/cs_dup_state.json (original id -> copy id). Log: logs/cs_dup.log.
nohup python jobs/cs_dup.py > logs/cs_dup.log 2>&1 &      (run from /scratch/$USER/carracing)
"""
import json
import os
import re
import subprocess
import time

STATE = "jobs/cs_dup_state.json"
ACCOUNTS = ["condo_cs_zaki", "condo_cs_rahwan"]
NOT_MINE = re.compile(r"^(s4-|s5P-|s5R-|ldd)")
OB_STATES = "data/states_truerich_obst.npz"
NO_RETRY = set()                                  # originals whose copy failed: not copied again


def _game(r):
    return {"lunar": "ll_common", "reacher": "rc_common", "bic": "bic_common"}[r]


def _wm(r, s):
    if s == 0:
        return {"lunar": "results/lunar/wm_mlp_v2.pt", "reacher": "results/reacher/wm_mlp.pt", "bic": "results/bic/wm_mlp.pt"}[r]
    return f"results/{r}/wm_seed{s}.pt"


def _sc_seed(kind, a, f, s):
    """car data-size runs with training seed s (jobs/submit_obst_scale.sh with SEED)."""
    sx = f"_seed{s}"
    nm = (f"qwen2b_obst_nz_f{f}" if a == "vlm" else f"cnn_obst_nz_f{f}") + sx
    enc = ("vlmstate:" if a == "vlm" else "cnnstate:") + f"results/vlmft/{nm}"
    tag = f"ob_{a}nz_f{f}{sx}"
    if kind == "rd":
        ep = round((4 if a == "vlm" else 10) / float(f))
        return "jobs/obst_reader.sbatch", {"ARCH": a, "EPOCHS": str(ep), "NAME": nm, "P_NOISE": "0.3", "FRAC": f, "SEED": s}
    if kind == "dag":
        n = int(round(float(f) * 270))
        return "jobs/dagger_gpu.sh", {"TSEED": s, "CR_OBST": "1", "ENC": enc, "DYN": "mlp", "STATES": OB_STATES,
                                      "TEACHER": "planner_true", "TAG": tag, "N_TRACKS": "20", "PAR": "4",
                                      "MAIN_DIR": "results/scale/obst", "EVAL_RC": "1",
                                      "EXTRA": f"--pessimism 3 --n_pool_eps {n} --P 15 --seed {s} --wm_seed {s}"}
    return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_sc_{tag}.txt", "NPAR": "5", "CR_OBST": "1"}


def spec(name):
    """job name -> (script, environment) as it was submitted, or None."""
    m = re.fullmatch
    if name in ("bic_fix2", "bic_imag"):
        return f"jobs/{name}.sbatch", {}
    if name == "cf_pipe_games":
        return "jobs/cf_pipe_games.sbatch", {}
    if name == "cf_pipe_obst":
        return "jobs/cf_pipe_obst.sbatch", {}
    if name == "cf_all_seeds":
        return "jobs/cf_all_seeds.sbatch", {}
    if name == "cf_rd_games":
        return "jobs/cf_reader_games.sbatch", {}
    if (x := m(r"dreamer_bic_aug_s(\d)", name)):
        return "jobs/dreamer_bic.sbatch", {"SEED": x[1], "AUG": "1"}
    if (x := m(r"dreamer_aug_(lunar|reacher|carobst)_s(\d)", name)):
        return "jobs/dreamer_games.sbatch", {"G": x[1], "SEED": x[2], "AUG": "1"}
    if name == "repro_obst":
        return "jobs/gpu_batch.sbatch", {"TASKS": "jobs/tasks_repro_obst.txt", "NPAR": "6", "CR_OBST": "1"}
    if (x := m(r"dreamer_bic_s(\d)", name)):
        return "jobs/dreamer_bic.sbatch", {"SEED": x[1]}
    if (x := m(r"(imag|fix)_(ll|rc)_common", name)):
        return f"jobs/games_{x[1]}.sbatch", {"GAME": f"{x[2]}_common"}
    if (x := m(r"scale_(ll|rc)_n(\d+)", name)):
        return "jobs/games_scale.sbatch", {"GAME": f"{x[1]}_common", "N": x[2]}
    if (x := m(r"scale_(ll|rc|bic)_n(\d+)_s(\d)", name)):
        return "jobs/games_scale.sbatch", {"GAME": f"{x[1]}_common", "N": x[2], "SEED": x[3]}
    if (x := m(r"ob_planner_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_obst_planner_seed{x[1]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"ob_dream_eval_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_obst_dream_seed{x[1]}.txt", "NPAR": "6", "CR_OBST": "1"}
    if (x := m(r"ob_dream_train_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_obst_dream_train_seed{x[1]}.txt", "NPAR": "1", "CR_OBST": "1"}
    if (x := m(r"bic_scale_n(\d+)", name)):
        return "jobs/bic_scale.sbatch", {"N": x[1]}
    if (x := m(r"dreamer_(lunar|reacher|carobst)_s(\d)", name)):
        return "jobs/dreamer_games.sbatch", {"G": x[1], "SEED": x[2]}
    if (x := m(r"sc_(rd|dag|st)_(vlm|cnn)_f([0-9.]+)_seed(\d)", name)):
        return _sc_seed(x[1], x[2], x[3], x[4])
    if (x := m(r"sc_rd_(vlm|cnn)_f([0-9.]+)", name)):
        a, f = x[1], x[2]
        ep = round((4 if a == "vlm" else 10) / float(f))
        nm = f"qwen2b_obst_nz_f{f}" if a == "vlm" else f"cnn_obst_nz_f{f}"
        return "jobs/obst_reader.sbatch", {"ARCH": a, "EPOCHS": str(ep), "NAME": nm, "P_NOISE": "0.3", "FRAC": f}
    if (x := m(r"sc_dag_(vlm|cnn)_f([0-9.]+)", name)):
        a, f = x[1], x[2]
        enc = f"vlmstate:results/vlmft/qwen2b_obst_nz_f{f}" if a == "vlm" else f"cnnstate:results/vlmft/cnn_obst_nz_f{f}"
        n = int(round(float(f) * 270))
        return "jobs/dagger_gpu.sh", {"CR_OBST": "1", "ENC": enc, "DYN": "mlp", "STATES": OB_STATES,
                                      "TEACHER": "planner_true", "TAG": f"ob_{a}nz_f{f}", "N_TRACKS": "20", "PAR": "4",
                                      "MAIN_DIR": "results/scale/obst", "EVAL_RC": "1",
                                      "EXTRA": f"--pessimism 3 --n_pool_eps {n} --P 15"}
    if (x := m(r"sc_st_(vlm|cnn)_f([0-9.]+)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_sc_ob_{x[1]}nz_f{x[2]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"fix_obst_planner_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_fix_obst_planner_seed{x[1]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"fix_dag_(vlm|cnn)_obst_seed(\d)", name)):
        a, s_ = x[1], x[2]
        enc = (f"vlmstate:results/vlmft/qwen2b_obst_nz_seed{s_}" if a == "vlm" else f"cnnstate:results/vlmft/cnn_obst_nz_seed{s_}")
        return "jobs/dagger_gpu.sh", {"CR_OBST": "1", "ENC": enc, "DYN": "mlp_ms", "STATES": OB_STATES,
                                      "TEACHER": "planner_true", "TAG": f"ob_{a}nz_wmms_seed{s_}", "N_TRACKS": "20", "PAR": "4",
                                      "MAIN_DIR": "results/fix/obst", "EVAL_RC": "1", "TSEED": s_,
                                      "EXTRA": f"--pessimism 3 --n_pool_eps 300 --P 15 --seed {s_} --wm_seed {s_}"}
    if (x := m(r"fix_st_(vlm|cnn)_obst_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_fix_ob_{x[1]}nz_wmms_seed{x[2]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if name == "fix_obst_planner":
        return "jobs/gpu_batch.sbatch", {"TASKS": "jobs/tasks_fix_obst_planner.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"fix_dag_(vlm|cnn)_obst", name)):
        a = x[1]
        enc = "vlmstate:results/vlmft/qwen2b_obst_nz" if a == "vlm" else "cnnstate:results/vlmft/cnn_obst_nz"
        return "jobs/dagger_gpu.sh", {"CR_OBST": "1", "ENC": enc, "DYN": "mlp_ms", "STATES": OB_STATES,
                                      "TEACHER": "planner_true", "TAG": f"ob_{a}nz_wmms", "N_TRACKS": "20", "PAR": "4",
                                      "MAIN_DIR": "results/fix/obst", "EVAL_RC": "1",
                                      "EXTRA": "--pessimism 3 --n_pool_eps 300 --P 15"}
    if (x := m(r"fix_st_(vlm|cnn)_obst", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_fix_ob_{x[1]}nz_wmms.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"gm_(lunar|reacher|bic)_seed(\d)", name)):
        return "jobs/gemma_game.sbatch", {"GAME": _game(x[1]), "SEED": x[2]}
    if (x := m(r"gm_dg_(lunar|reacher|bic)_seed(\d)", name)):
        r, s = x[1], int(x[2])
        lam = 10 if r == "lunar" else 3
        env = {"GAME": _game(r), "TAG": f"gemma_wmpriv_seed{s}", "TEACHER": "planner_true",
               "STATE": f"reader:results/{r}/readers/gemma_seed{s}", "MAIN_DIR": f"results/seeds/{r}",
               "PL": f"--wm {_wm(r, s)} --P 15 --lam {lam}"}
        if s > 0:
            env["TSEED"] = str(s)
        return f"jobs/{ {'lunar': 'lunar', 'reacher': 'rc', 'bic': 'bic'}[r] }_dagger.sbatch", env
    if (x := m(r"bic_(vae|vaedr)_seed(\d)", name)):
        env = {"NAME": x[1], "SEED": x[2], "MAIN_DIR": "results/seeds/bic", "VP": "--P 15"}
        if x[1] == "vaedr":
            env["RC"] = "1"
        return "jobs/bic_vae.sbatch", env
    if (x := m(r"seed_bic_(\d)", name)):
        return "jobs/seed_ll.sbatch", {"GAME": "bic_common", "SEED": x[1]}
    if (x := m(r"bic_dg_(vlm|cnn)_seed(\d)", name)):
        r, s = x[1], x[2]
        return "jobs/bic_dagger.sbatch", {"TAG": f"{r}_wmpriv_seed{s}", "TEACHER": "planner_true",
                                          "STATE": f"reader:results/bic/readers/{r}_seed{s}", "TSEED": s,
                                          "MAIN_DIR": "results/seeds/bic",
                                          "PL": f"--wm results/bic/wm_seed{s}.pt --P 15 --lam 3"}
    if (x := m(r"ob_dag_gemma_seed(\d)", name)):
        s = x[1]
        return "jobs/dagger_gpu.sh", {"CR_OBST": "1", "ENC": f"vlmstate:results/vlmft/gemma4_obst_nz_seed{s}",
                                      "DYN": "mlp", "STATES": OB_STATES, "TEACHER": "planner_true",
                                      "TAG": f"ob_gemmanz_wmpriv_seed{s}", "N_TRACKS": "20", "PAR": "4",
                                      "MAIN_DIR": "results/seeds/obst", "EVAL_RC": "1", "TSEED": s,
                                      "EXTRA": f"--pessimism 3 --n_pool_eps 300 --P 15 --seed {s} --wm_seed {s}"}
    if (x := m(r"rep_(lunar|reacher|bic)_s(\d)_fill", name)):
        return "jobs/games_seedrep.sbatch", {"GAME": _game(x[1]), "SEED": x[2]}
    if (x := m(r"rep_(lunar|reacher|bic)_s(\d)", name)):
        return "jobs/games_seedrep.sbatch", {"GAME": _game(x[1]), "SEED": x[2]}
    if (x := m(r"scale_tune_(ll|rc|bic)_common", name)):
        return "jobs/games_scale_tune.sbatch", {"GAME": f"{x[1]}_common"}
    if (x := m(r"cfaug_(ll|rc|bic)_common", name)):
        return "jobs/games_cfaug.sbatch", {"GAME": f"{x[1]}_common"}
    if (x := m(r"norc_(ll|rc|bic)_s(\d)", name)):
        return "jobs/games_norc.sbatch", {"GAME": f"{x[1]}_common", "SEED": x[2]}
    if (x := m(r"norc_rd_(vlm|cnn)_seed(\d)", name)):
        a, s_ = x[1], x[2]; sx = "" if s_ == "0" else f"_seed{s_}"
        nm = (f"qwen2b_obst_nz_norc{sx}" if a == "vlm" else f"cnn_obst_nz_norc{sx}")
        return "jobs/obst_reader.sbatch", {"ARCH": a, "EPOCHS": "4" if a == "vlm" else "10", "NAME": nm, "P_NOISE": "0.3",
                                           "P_RC": "0", "SEED": s_}
    if (x := m(r"norc_planner_obst_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_obst_norc_seed{x[1]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"val_(ll|rc|bic)_s(\d)", name)):                      # planner + terminal value (games)
        return "jobs/games_value.sbatch", {"GAME": f"{x[1]}_common", "SEED": x[2]}
    if (x := m(r"val_obst_s(\d)", name)):                              # planner + terminal value (CarRacing)
        return "jobs/obst_value.sbatch", {"SEED": x[1]}
    if (x := m(r"dino_(ll|rc|bic)_s(\d)", name)):                     # DINOv2 readers (games)
        return "jobs/games_dino.sbatch", {"GAME": f"{x[1]}_common", "SEED": x[2]}
    if (x := m(r"dino_rd_obst_seed(\d)", name)):                       # DINOv2 readers (CarRacing)
        sx = "" if x[1] == "0" else f"_seed{x[1]}"
        return "jobs/obst_reader.sbatch", {"ARCH": "dino", "EPOCHS": "4", "NAME": f"dino_obst_nz{sx}", "P_NOISE": "0.3",
                                           "P_RC": "0.5", "SEED": x[1]}
    if (x := m(r"dino_planner_obst_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_obst_dino_seed{x[1]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"dino_score_obst_seed(\d)", name)):
        return "jobs/obst_dino_score.sbatch", {"SEED": x[1]}
    if (x := m(r"ob_dag_dino_seed(\d)", name)):
        s_ = x[1]; sx = "" if s_ == "0" else f"_seed{s_}"
        return "jobs/dagger_gpu.sh", {"CR_OBST": "1", "ENC": f"dinostate:results/vlmft/dino_obst_nz{sx}", "DYN": "mlp",
                                      "STATES": OB_STATES, "TEACHER": "planner_true", "TAG": f"ob_dinonz_wmpriv_seed{s_}",
                                      "N_TRACKS": "20", "PAR": "4", "MAIN_DIR": "results/seeds/obst", "EVAL_RC": "1",
                                      "TSEED": s_, "EXTRA": f"--pessimism 3 --n_pool_eps 300 --P 15 --seed {s_} --wm_seed {s_}"}
    if (x := m(r"st_dino_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_st_dino_seed{x[1]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"cfs_(ll|rc|bic)_s(\d)", name)):                      # moved-scene readers, training seeds 1-2
        return "jobs/games_cfaug_seed.sbatch", {"GAME": f"{x[1]}_common", "SEED": x[2]}
    if (x := m(r"cfaug_rd_(vlm|cnn)_seed(\d)", name)):                 # CarRacing moved-scene readers
        a, s_ = x[1], x[2]; sx = "" if s_ == "0" else f"_seed{s_}"
        nm = (f"qwen2b_obst_nz_cfaug{sx}" if a == "vlm" else f"cnn_obst_nz_cfaug{sx}")
        return "jobs/obst_reader.sbatch", {"ARCH": a, "EPOCHS": "4" if a == "vlm" else "10", "NAME": nm, "P_NOISE": "0.3",
                                           "P_RC": "0.5", "SEED": s_,
                                           "EXTRA": "data/rollouts_obst_moved data/states_obst_moved.npz"}
    if (x := m(r"cfaug_planner_obst_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_obst_cfaug_seed{x[1]}.txt", "NPAR": "5", "CR_OBST": "1"}
    if (x := m(r"cfaug_score_obst_seed(\d)", name)):
        return "jobs/obst_cfaug_score.sbatch", {"SEED": x[1]}
    if (x := m(r"st_gemma_seed(\d)", name)):
        return "jobs/gpu_batch.sbatch", {"TASKS": f"jobs/tasks_st_gemma_seed{x[1]}.txt", "NPAR": "5", "CR_OBST": "1"}
    return None


def needs_mujoco(name, env):
    """jobs that render Reacher / Ball-in-Cup (MuJoCo, EGL): cn271 (H200) cannot (no EGL), cn270 can."""
    g = env.get("GAME", "") + " " + env.get("G", "")
    return bool(re.search(r"reacher|bic|rc_common|cf_rd_games|cf_pipe_games|cf_all_seeds", name)) or any(x in g for x in ("rc_common", "bic_common", "reacher"))


def sh(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env).stdout.strip()


def jobs():
    out = {}
    for line in sh(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%j|%T|%r|%P|%E"]).splitlines():
        i, n, st, r, p, dep = line.split("|")
        out[i] = dict(name=n, state=st, reason=r, part=p, dep=dep)
    return out


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def step(state, k):
    J = jobs()
    # pairs: resolve the race
    def to_copy(orig, dup, why):
        """cancel the original; jobs that depended on it now wait for the copy."""
        sh(["scancel", orig])
        for i, j in J.items():
            if orig in j["dep"]:
                new = re.sub(r"\([^)]*\)", "", j["dep"]).replace(orig, dup)
                sh(["scontrol", "update", f"job={i}", f"Dependency={new}"])
                log("  dependency of", i, j["name"], "->", new)
        log("copy", dup, why, ": cancelled the original", orig)

    for orig, dup in list(state.items()):
        o, d = J.get(orig), J.get(dup)
        if d is None:                                    # the copy left the queue
            if o is not None:
                st = sh(["sacct", "-j", dup, "-X", "-n", "-o", "State"]).split()
                if st and st[0] == "COMPLETED":          # it did the work: the original is not needed
                    to_copy(orig, dup, f"{o['name']} completed on cs")
                else:                                    # it failed / was cancelled: the original stays, no new copy
                    NO_RETRY.add(orig)
                    log("copy", dup, o["name"], "ended", st[:1], "- the original", orig, "stays queued")
            del state[orig]
            continue
        if o is None:                                    # original gone (cancelled for the copy, or ended): keep the copy
            continue
        if d["state"] == "RUNNING" and o["state"] in ("PENDING", "RUNNING"):   # both may start in the same 2 minutes
            to_copy(orig, dup, f"{d['name']} started on cs")
        elif o["state"] == "RUNNING" and d["state"] == "PENDING":
            sh(["scancel", dup])
            log("original", orig, o["name"], "started on nvidia: cancelled the copy", dup)
            del state[orig]
    # new copies for jobs waiting for resources on nvidia
    have = set(state) | set(state.values()) | NO_RETRY
    for i, j in J.items():
        if i in have or j["state"] != "PENDING" or j["part"] != "nvidia" or NOT_MINE.match(j["name"]):
            continue
        if "Dependency" in j["reason"] or j["dep"] not in ("", "(null)"):
            continue
        sp = spec(j["name"])
        if sp is None:
            continue
        script, env = sp
        acct = ACCOUNTS[k[0] % 2]; k[0] += 1
        e = dict(os.environ, **env)
        ex = ["--exclude=cn271"] if needs_mujoco(j["name"], env) else []
        new = sh(["sbatch", "--parsable", "-A", acct, "-p", "cs", "--gres=gpu:1", "--constraint=hopper", *ex,
                  f"--job-name={j['name']}", "--export=ALL", script], env=e)
        if new.isdigit():
            state[i] = new
            log("copy of", i, j["name"], "on cs:", new, acct, env)
        else:
            log("could not copy", i, j["name"], new)


def dry():
    for i, j in sorted(jobs().items()):
        if j["state"] == "PENDING" and not NOT_MINE.match(j["name"]):
            sp = spec(j["name"])
            ok = sp is not None and os.path.exists(sp[0])
            print(i, j["name"], j["reason"], "->", sp if sp else "NO SPEC", "" if ok or sp is None else "SCRIPT MISSING")


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "dry":
        return dry()
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    k = [0]
    while True:
        try:
            step(state, k)
            json.dump(state, open(STATE, "w"), indent=1)
        except Exception as ex:                          # keep racing; report
            log("error", repr(ex))
        time.sleep(120)


if __name__ == "__main__":
    main()
