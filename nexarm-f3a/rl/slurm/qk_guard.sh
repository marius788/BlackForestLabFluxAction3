# run_guarded <log file> <command...>: restart the command if its workers cannot start.
# systemd (RemoveIPC) deletes the semaphores of a user in /dev/shm when their last login session ends. If that
# happens while the worker processes start, every worker dies with "SemLock._rebuild ... FileNotFoundError" and
# the pool respawns them forever: the job hangs and blocks the GPU (job 795_1, 2026-12-23).
run_guarded() {
    local log=$1 try pid before now rc
    shift
    for try in 1 2 3 4 5 6; do
        before=$(grep -c "SemLock._rebuild" "$log" || true)
        setsid "$@" &
        pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            sleep "${QK_GUARD_POLL:-15}"
            now=$(grep -c "SemLock._rebuild" "$log" || true)
            if [ $((now - before)) -ge 8 ]; then
                echo "guard: workers lost their semaphores, restart $try"
                kill -KILL -- "-$pid" 2>/dev/null || true
                wait "$pid" 2>/dev/null || true
                continue 2
            fi
        done
        rc=0
        wait "$pid" || rc=$?
        return "$rc"
    done
    echo "guard: gave up after 6 starts"
    return 1
}
