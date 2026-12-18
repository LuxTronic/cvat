### Added

- \[Lux\] A task annotations `PATCH` can name the `updated_date` it read for
  each job in an `X-Lux-Expected-Job-Dates` header. CVAT locks the task's
  job rows, refuses the write with 412 if any job was saved since, and
  otherwise answers `X-Lux-Precondition: checked` with every job's new date
  in `X-Lux-Job-Dates`. The Workbench MCP's box edits use it so an
  annotator's save is never overwritten
  (LuxTronic ml-infrastructure#1738).
