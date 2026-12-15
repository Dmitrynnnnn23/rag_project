# Вставь целиком в новую ячейку старого 06b после завершения предыдущей.
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from time import monotonic

workers = 4
bench = dict(workers=workers, mode='A100-80GB-resume')
judge_scores = read_scores(checkpoint)
print('Уже принято', len(judge_scores), '/', len(rows), flush=True)
if judge_scores:
    print('Копия', save_archive(judge_scores, bench), flush=True)

def resume_gemma(todo):
    failed = failed_attempts()
    queue = iter(todo)
    pending = {}
    pool_workers = ThreadPoolExecutor(max_workers=workers)
    start = last = monotonic()
    initial = len(judge_scores)
    completed = 0

    def submit():
        k = next(queue, None)
        if k is not None:
            task = pool_workers.submit(judge_pair, k, failed.get(k, 0), workers)
            pending[task] = k

    try:
        for _ in range(workers):
            submit()
        while pending:
            ready, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            if not ready:
                idle = int(monotonic() - last)
                print(f'Ждём ответ {idle} с · в работе {len(pending)} · принято {len(judge_scores)}', flush=True)
                if idle >= 360:
                    raise RuntimeError('За 6 минут ни одна пара не завершилась. Проверь gemma.log.')
                continue

            last = monotonic()
            failure = None
            for task in ready:
                k = pending.pop(task)
                try:
                    record, errors = task.result()
                except Exception as e:
                    print('Ошибка для пары', k, str(e)[:250], flush=True)
                    failure = e
                    continue
                for err in errors:
                    append_json(output / 'errors.jsonl', err)
                completed += 1
                if record is None:
                    print('Оставляю на повтор', k, flush=True)
                    continue
                if (record['query_id'], record['doc_id']) != k or k in judge_scores:
                    raise ValueError(f'Проверь ключ {k}')
                append_json(checkpoint, record)
                judge_scores[k] = record
                if len(judge_scores) % 100 == 0:
                    save_archive(judge_scores, bench)
            if failure is not None:
                raise failure
            if completed <= workers or completed % 8 < len(ready) or completed == len(todo):
                speed = 60 * (len(judge_scores) - initial) / max(monotonic() - start, 0.001)
                print(f'Проверено {completed}/{len(todo)} · принято всего {len(judge_scores)}/{len(rows)} · {speed:.2f} пар/мин', flush=True)
            for _ in ready:
                submit()
    finally:
        pool_workers.shutdown(wait=False, cancel_futures=True)

if len(judge_scores) < len(rows):
    load_judge(workers, restart=True)
    try:
        for attempt_no in range(3):
            todo = [k for k in sorted(rows, key=lambda x: x[0]) if k not in judge_scores]
            if not todo:
                break
            print('Проход', attempt_no + 1, '· осталось', len(todo), flush=True)
            resume_gemma(todo)
    finally:
        judge_scores = read_scores(checkpoint)
        print('Принято', len(judge_scores), '/', len(rows), flush=True)
        print('Архив', save_archive(judge_scores, bench), flush=True)
else:
    print('Все оценки уже на диске.')
