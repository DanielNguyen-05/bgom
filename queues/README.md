Queue files: one shell command per line, run in order by `tools/run_queue.sh`
(`QUEUE=queues/<file>.txt bash slurm/submit.sh queue` or `queue_cpu`).
`<file>.txt.done` / `<file>.txt.failed` record progress. Make them with
`tools/make_ablation_queue.sh` or `kubric_gen/list_jobs.sh`, or by hand.
