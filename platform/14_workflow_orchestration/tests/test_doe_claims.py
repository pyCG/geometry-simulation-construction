"""wbpipe.doe_fe claims shared by DoE instances on several cluster nodes (24 Nov 2026): "host pid job" files."""
import os
import socket

from wbpipe import doe_fe


def test_claim_takes_a_free_case_and_refuses_a_held_one(tmp_path):
    c = tmp_path / "case"
    assert doe_fe._claim(c)                                          # free: taken
    assert c.read_text().split()[:2] == [socket.gethostname(), str(os.getpid())]
    assert not doe_fe._claim(c)                                      # held by this living process


def test_stale_claim_of_a_dead_process_on_this_node_is_taken_over(tmp_path):
    c = tmp_path / "case"
    c.write_text(f"{socket.gethostname()} 999999 ")                  # no such pid
    assert doe_fe._claim(c)


def test_old_format_claim_still_works(tmp_path):
    c = tmp_path / "case"
    c.write_text("999999")
    assert doe_fe._claim(c)
    c.write_text(str(os.getpid()))
    assert not doe_fe._claim(c)


def test_other_node_claim_follows_the_slurm_job(tmp_path, monkeypatch):
    c = tmp_path / "case"
    monkeypatch.setenv("SLURM_JOB_ID", "200")
    c.write_text("othernode 1234 100")
    monkeypatch.setattr(doe_fe, "_slurm_job_running", lambda job: True)
    assert not doe_fe._claim(c)                                      # job 100 runs: held
    monkeypatch.setattr(doe_fe, "_slurm_job_running", lambda job: False)
    assert doe_fe._claim(c)                                          # job 100 gone: taken over
    c.write_text("othernode 1234 200")                               # my own job id on another node = earlier run of a requeued job
    assert doe_fe._claim(c)
    c.write_text("othernode 1234 ")                                  # another machine, no Slurm: cannot be checked, keep it
    assert not doe_fe._claim(c)
