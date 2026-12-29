// SPDX-License-Identifier: MIT
// Only a completed child reporting a failed check may be skipped. Missing
// executables, setup exceptions and filesystem errors still stop the run.
export class FailedCheck extends Error {
  constructor(step, log, {status, signal, stderr}) {
    const detail = stderr?.trim().split(/\r?\n/).at(-1)?.slice(0, 1000);
    super(`${step} failed (${signal ?? status}).${detail ? ' ' + detail : ''} See ${log}`);
    this.failure = {step, log, exitCode: status, signal, detail: detail || ''};
  }
}

export function runChecks(jobs, keepGoing, report) {
  const checks = [];
  let failed = 0;
  for (const job of jobs) {
    let entry;
    try {
      entry = {name: job.name, status: 'passed', result: job.check()};
    } catch (error) {
      if (!(error instanceof FailedCheck)) throw error;
      entry = {name: job.name, status: 'failed', result: error.message, failure: error.failure};
      ++failed;
    }
    checks.push(entry);
    report(entry);
    if (entry.failure && (!keepGoing || job.setup)) break;
  }
  return {checks, failed, total: jobs.length};
}
