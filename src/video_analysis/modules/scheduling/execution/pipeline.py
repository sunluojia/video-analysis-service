"""执行单项任务，并在同一事务里保存结果、推进后继阶段、写入回传事件。"""

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import quote
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from video_analysis.core.common.clock import utcnow
from video_analysis.core.database.engine import Database
from video_analysis.core.storage.workspace import Workspace
from video_analysis.modules.ai.batch.models import BatchJob
from video_analysis.modules.ai.call.models import AiProfile, CallOutcome, Usage
from video_analysis.modules.ai.call.repository import CallRepository
from video_analysis.modules.ai.call.service import CallService
from video_analysis.modules.analysis.job.models import Job, JobKind, JobStatus, MediaInfo
from video_analysis.modules.analysis.job.repository import JobRepository
from video_analysis.modules.analysis.job.results import (
    Listening,
    Recognition,
    SummaryDecision,
    merge_listening,
)
from video_analysis.modules.analysis.upstream.service import UpstreamService
from video_analysis.modules.scheduling.execution.ports import (
    Answer,
    InvalidModelOutput,
    MaterialMissing,
    Materials,
    Media,
    Rejected,
    VideoAi,
    VideoMaterial,
)
from video_analysis.modules.scheduling.execution.telemetry import task_timing
from video_analysis.modules.scheduling.task.models import RetryPolicy, Task, TaskKind, TaskStatus
from video_analysis.modules.scheduling.task.repository import TaskRepository

log = logging.getLogger(__name__)
CLEANUP_BATCH_SIZE = 10

EXTRACTION = frozenset({TaskKind.EXTRACT_FRAMES, TaskKind.EXTRACT_AUDIO})
PREPARATION = EXTRACTION | {TaskKind.LISTEN}
"""完成后需要检查能否开始识别的阶段。"""


class WorkerLost(Exception):
    """任务租约到期仍未结束，执行它的 Worker 已中断。"""


class Pipeline:
    def __init__(
        self,
        database: Database,
        workspace: Workspace,
        materials: Materials,
        media: Media,
        ai: VideoAi,
        retry: RetryPolicy,
        media_timeout: timedelta,
        retention: timedelta,
        failed_retention: timedelta,
    ) -> None:
        self._database = database
        self._workspace = workspace
        self._materials = materials
        self._media = media
        self._ai = ai
        self._retry = retry
        self._media_timeout = media_timeout
        self._retention = retention
        self._failed_retention = failed_retention

    async def run(self, claimed: Task, profile: AiProfile | None = None) -> None:
        """执行一项已领取的任务。AI 任务使用领取时确定的配置，执行期间不再读取路由。"""
        started = perf_counter()
        usage = None
        try:
            if profile is None:
                output = await self._process_media(claimed)
            elif claimed.kind == TaskKind.SUMMARIZE:
                candidates = (await self._job(claimed)).summary.candidates()
                async with asyncio.timeout(profile.timeout_seconds):
                    answer = await self._ai.summarize(profile, candidates)
                usage = answer.usage
                output = self._summary_output(answer.value, candidates)
            elif claimed.kind == TaskKind.RECOGNIZE:
                job, listening = await self._recognition_inputs(claimed)
                material = self._video_material(job, listening)
                async with asyncio.timeout(profile.timeout_seconds):
                    answer = await self._ai.recognize(profile, material)
                usage = answer.usage
                output = self._recognition_output(answer.value, job, listening)
            else:
                assert claimed.segment is not None, "听音任务对应一个音频段"
                segment = self._workspace.segment(claimed.job_id, claimed.segment)
                async with asyncio.timeout(profile.timeout_seconds):
                    answer = await self._ai.listen(profile, segment)
                usage, output = answer.usage, answer.value
        except Exception as error:
            task_timing(claimed, "execute", started, outcome="failed")
            await self._failed(claimed, error, profile, usage)
        else:
            task_timing(claimed, "execute", started)
            await self._succeeded(claimed, output, profile, usage)

    async def settle(
        self,
        claimed: Task,
        profile: AiProfile,
        answer: Answer[Any] | Exception,
        *,
        batch: BatchJob,
    ) -> None:
        """保存百炼 Batch 的结果，与实时调用走同样的整理、校验和推进。"""
        if isinstance(answer, Exception):
            await self._failed(claimed, answer, profile)
            return
        try:
            if claimed.kind == TaskKind.SUMMARIZE:
                output = self._summary_output(answer.value, batch.submitted_candidates(claimed.id))
            else:
                job, listening = await self._recognition_inputs(claimed)
                output = self._recognition_output(answer.value, job, listening)
        except Exception as error:
            await self._failed(claimed, error, profile, answer.usage)
        else:
            await self._succeeded(claimed, output, profile, answer.usage)

    async def batch_material(self, task: Task) -> VideoMaterial | list[str]:
        """百炼 Batch 请求的输入：识别用画面和听音结果，汇总用候选标签。"""
        if task.kind == TaskKind.RECOGNIZE:
            job, listening = await self._recognition_inputs(task)
            return self._video_material(job, listening)
        return (await self._job(task)).summary.candidates()

    async def recover_expired(self) -> None:
        """回收租约到期的任务：媒体作业重新排队，AI 请求转人工核查。"""
        now = utcnow()
        async with self._database.transaction() as session:
            tasks, calls = TaskRepository(session), CallRepository(session)
            for task, job in await tasks.lock_expired_with_jobs(now, CLEANUP_BATCH_SIZE):
                # 阶段租约与对应调用在同一事务内结算，迟到写回须先通过阶段租约检查。
                await self._record_failure(session, task, job, WorkerLost("Worker 执行中断"), now)
                if task.kind.uses_ai:
                    await calls.finish(task, CallOutcome.LOST, now)
            await calls.expire_orphans(now, CLEANUP_BATCH_SIZE)

    async def discard_expired(self) -> None:
        """清理过了保留期的抽帧图片和音频段。"""
        now = utcnow()
        failed: set[UUID] = set()
        for _ in range(CLEANUP_BATCH_SIZE):
            async with self._database.transaction() as session:
                job = await JobRepository(session).next_expired_artifact_job(now, exclude=failed)
                if job is None:
                    return
                if await self._workspace.discard(job.id):
                    job.artifacts_until = None
                else:
                    failed.add(job.id)

    async def _process_media(self, task: Task) -> MediaInfo | Job | int | list[int]:
        job = await self._job(task) if task.kind == TaskKind.FETCH else None
        source = self._workspace.source(task.job_id)
        async with asyncio.timeout(self._media_timeout.total_seconds()):
            if job is not None:
                return await self._fetch(task, job, source)
            if task.kind == TaskKind.EXTRACT_FRAMES:
                target = await self._workspace.fresh(task.job_id, "frames")
                return await self._media.extract_frames(source, target)
            target = await self._workspace.fresh(task.job_id, "audio")
            return await self._media.extract_audio(source, target)

    async def _fetch(self, task: Task, job: Job, source: Path) -> MediaInfo | Job:
        """有相同分析的结果时直接采用；否则先从共用素材目录取，没有再下载，校验后读取媒体信息。"""
        if job.video.allow_reuse:
            async with self._task_transaction(task, "reuse_lookup") as session:
                key = await self._analysis_key(session, job)
                earlier = await JobRepository(session).reusable(key)
            if earlier:
                return earlier
        material = job.video.material
        if not await self._workspace.take(material.sha256, material.size, source):
            await self._materials.download(material, source)
        return await self._media.probe(source)

    def _video_material(self, job: Job, listening: Listening) -> VideoMaterial:
        frames = self._workspace.frames(job.id)
        if not frames:
            raise Rejected("没有抽帧图片，不能识别；请重新分析这个视频")
        video = job.video
        return VideoMaterial(frames, listening, video.description, video.topics)

    @staticmethod
    def _recognition_output(
        value: Recognition, job: Job, listening: Listening
    ) -> tuple[Listening, Recognition]:
        value.drop_unseen_evidence(job.frame_count or 0)
        return listening, value

    @staticmethod
    def _summary_output(value: SummaryDecision, candidates: list[str]) -> dict[str, list[str]]:
        try:
            return {"tags": value.apply(candidates)}
        except ValueError as error:
            raise InvalidModelOutput(str(error)) from error

    async def _recognition_inputs(self, task: Task) -> tuple[Job, Listening]:
        async with self._task_transaction(task, "input") as session:
            job, results = await TaskRepository(session).job_with_listening(task.job_id)
        return job, merge_listening(results)

    async def _job(self, task: Task) -> Job:
        async with self._task_transaction(task, "input") as session:
            return await JobRepository(session).require(Job, task.job_id)

    @asynccontextmanager
    async def _task_transaction(self, task: Task, phase: str) -> AsyncIterator[AsyncSession]:
        started = perf_counter()
        outcome = "error"
        try:
            async with self._database.transaction() as session:
                yield session
            outcome = "ok"
        finally:
            task_timing(task, phase, started, database=True, outcome=outcome)

    async def _succeeded(
        self, claimed: Task, output, profile: AiProfile | None, usage: Usage | None
    ) -> None:
        async with self._task_transaction(claimed, "writeback") as session:
            now = utcnow()
            current = await TaskRepository(session).lock_current_with_job(claimed)
            if claimed.kind.uses_ai:
                await CallRepository(session).finish(
                    claimed, CallOutcome.SUCCEEDED, now, usage=usage
                )
            if current is None:
                return
            task, job = current
            await self._advance(session, task, job, output, profile, now)
        if claimed.kind in EXTRACTION and job.media_extracted:
            # 图片和音频都已抽好，原视频不再需要；识别和补跑都用抽好的图片和音频。
            await self._workspace.discard_source(job.id)

    async def _failed(
        self,
        claimed: Task,
        error: Exception,
        profile: AiProfile | None,
        usage: Usage | None = None,
    ) -> None:
        log.warning(
            "任务失败 job_id=%s task_id=%s stage=%s error=%s",
            claimed.job_id,
            claimed.id,
            claimed.kind,
            describe(error),
        )
        async with self._task_transaction(claimed, "writeback") as session:
            now = utcnow()
            current = await TaskRepository(session).lock_current_with_job(claimed)
            if claimed.kind.uses_ai:
                outcome = (
                    CallOutcome.TIMED_OUT if isinstance(error, TimeoutError) else CallOutcome.FAILED
                )
                await CallRepository(session).finish(claimed, outcome, now, describe(error), usage)
            if current is not None:
                task, job = current
                await self._record_failure(session, task, job, error, now, profile)

    async def _advance(
        self,
        session: AsyncSession,
        task: Task,
        job: Job,
        output,
        profile: AiProfile | None,
        now: datetime,
    ) -> None:
        tasks, upstream = TaskRepository(session), UpstreamService(session)
        match task.kind:
            case TaskKind.FETCH if isinstance(output, Job):
                task.succeed(now, {"reused_from": output.external_id})
                job.reuse(output, now)
            case TaskKind.FETCH:
                material = job.video.material
                task.succeed(
                    now,
                    {
                        "size": material.size,
                        "sha256": material.sha256,
                        "duration": output.duration,
                        "has_audio": output.has_audio,
                    },
                )
                job.fetched(output)
                job.analysis_key = await self._analysis_key(session, job)
                tasks.add(Task(TaskKind.EXTRACT_FRAMES, job.id))
                if output.has_audio:
                    tasks.add(Task(TaskKind.EXTRACT_AUDIO, job.id))
            case TaskKind.EXTRACT_FRAMES:
                job.frame_count = output
                task.succeed(now, _frames_result(job))
            case TaskKind.EXTRACT_AUDIO:
                job.segment_count = len(output)
                task.succeed(now, _audio_result(job, output, self._media.segment_seconds))
                for segment in range(job.segment_count):
                    tasks.add(Task(TaskKind.LISTEN, job.id, segment))
            case TaskKind.LISTEN:
                task.succeed(now, output.model_dump(mode="json"))
            case TaskKind.RECOGNIZE:
                listening, recognition = output
                result = recognition.model_dump(mode="json")
                task.succeed(now, result)
                if await self._analysis_key(session, job, profile) != job.analysis_key:
                    # 分析期间切换了模型或提示词，这次结果不作为复用来源。
                    job.analysis_key = None
                job.complete(
                    {
                        "listening": listening.model_dump(mode="json"),
                        "recognition": {**result, "tags": recognition.display_tags(listening)},
                    },
                    now,
                )
            case TaskKind.SUMMARIZE:
                task.succeed(now, output)
                job.complete_summary(output["tags"], now)

        await upstream.report_task(job, task, now, profile)
        if task.kind == TaskKind.FETCH and job.segment_count == 0:
            await upstream.report_skipped(
                job, TaskKind.EXTRACT_AUDIO, "视频没有音轨，不需要听音", now
            )
        if (
            task.kind in PREPARATION
            and job.media_extracted
            and job.ready_for_recognition(await tasks.listened_count(job.id))
        ):
            tasks.add(Task(TaskKind.RECOGNIZE, job.id))
        if job.status == JobStatus.COMPLETED:
            await self._settle(upstream, job, now)

    async def _record_failure(
        self,
        session: AsyncSession,
        task: Task,
        job: Job,
        error: Exception,
        now: datetime,
        profile: AiProfile | None = None,
    ) -> None:
        message = describe(error)
        if task.kind.uses_ai and isinstance(error, TimeoutError | WorkerLost):
            task.hold_for_review(message, now)
        else:
            final = isinstance(error, Rejected | MaterialMissing)
            task.fail(
                message,
                now,
                None if final else self._retry,
                parse_failure=task.kind.uses_ai
                and isinstance(error, InvalidModelOutput | ValidationError),
            )
        upstream = UpstreamService(session)
        await upstream.report_task(job, task, now, profile)
        if task.status == TaskStatus.READY or job.status == JobStatus.FAILED:
            # 等待重试，或任务已因别的阶段失败而结束。
            return
        if task.status == TaskStatus.NEEDS_REVIEW:
            job.hold_for_review(message, now)
        else:
            job.fail(message, now)
        code = MaterialMissing.code if isinstance(error, MaterialMissing) else None
        await self._settle(upstream, job, now, code)

    async def _settle(
        self, upstream: UpstreamService, job: Job, now: datetime, error_code: str | None = None
    ) -> None:
        """任务结束：确定抽帧图片和音频段的保留期，回传结果。

        完成的按完成的保留期；失败和待核查的留给补跑复用，按另一个保留期。
        """
        if job.kind == JobKind.VIDEO and not job.reused_from:
            completed = job.status == JobStatus.COMPLETED
            job.artifacts_until = now + (self._retention if completed else self._failed_retention)
        await upstream.report_job(job, now, error_code)

    async def _analysis_key(
        self, session: AsyncSession, job: Job, recognize: AiProfile | None = None
    ) -> str | None:
        """素材、输入、媒体参数和模型配置的摘要；任何一项不同，结果都不能复用。"""
        kinds = [TaskKind.LISTEN] if recognize else [TaskKind.LISTEN, TaskKind.RECOGNIZE]
        profiles = await CallService(session).routed_many(kinds)
        listen = profiles.get(TaskKind.LISTEN)
        recognize = recognize or profiles.get(TaskKind.RECOGNIZE)
        if listen is None or recognize is None:
            return None
        video = job.video
        basis = {
            "sha256": video.material.sha256,
            "description": video.description,
            "topics": video.topics,
            "frame_count": self._media.frame_count,
            "segment_seconds": self._media.segment_seconds,
            "listen": listen.fingerprint,
            "recognize": recognize.fingerprint,
        }
        encoded = json.dumps(basis, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()


def _artifact_url(job: Job, kind: str, index: int) -> str:
    """阶段产物在本服务接口上的路径，调度中心加上注册的地址访问。"""
    return f"/api/jobs/{quote(job.external_id, safe='')}/{kind}/{index}"


def _frames_result(job: Job) -> dict:
    count, duration = job.frame_count or 0, job.duration or 0
    frames = [
        {"index": i, "at": round(i * duration / count, 1), "url": _artifact_url(job, "frames", i)}
        for i in range(count)
    ]
    return {"frame_count": count, "frames": frames}


def _audio_result(job: Job, indices: list[int], segment_seconds: int) -> dict:
    """各段的起止时间按它在原音轨中的切段序号计算。"""
    duration = job.duration or 0
    segments = [
        {
            "index": i,
            "start": original * segment_seconds,
            "end": min((original + 1) * segment_seconds, duration),
            "url": _artifact_url(job, "audio", i),
        }
        for i, original in enumerate(indices)
    ]
    result: dict = {"segment_count": len(indices), "segments": segments}
    if not indices:
        result["skip_reason"] = "数字静音或音频过短，不需要听音"
    return result


def describe(error: Exception) -> str:
    return str(error) or type(error).__name__
