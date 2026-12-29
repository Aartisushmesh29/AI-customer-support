"""Integration tests for `T4.3` `ReplyDraftingService` against PostgreSQL + `pgvector`."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from application.rag_retriever import RAGRetrievalResult, RetrievedChunk
from application.reply_drafting import ReplyDraftingService
from application.state_transitions import TicketTransitionService
from domain.entities import ContextFlag, TicketStatus, UserRole
from infrastructure.db.models import Ticket, User
from infrastructure.db.repositories import (
    ImmutableAuditLogRepository,
    OptimisticLockConflictError,
    TicketDraftRepository,
    TicketRepository,
)
from infrastructure.db.session import check_database_health, get_engine
from infrastructure.llm.adapters import MockLLMAdapter
from infrastructure.security.auth import hash_password
from infrastructure.security.pii_redaction import PIIRedactionService

pytestmark = pytest.mark.skipif(
    not check_database_health(),
    reason="PostgreSQL + pgvector database is not reachable in this environment.",
)


@pytest.fixture
def db_session() -> Iterator[Session]:
    """Yield a transactional SQLAlchemy session rolled back on teardown."""
    connection = get_engine().connect()
    transaction = connection.begin()
    session = Session(bind=connection, autoflush=False, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


def _create_triaged_ticket(session: Session, suffix: str) -> Ticket:
    user = User(
        id=uuid.uuid4(),
        email=f"t43-cust-{suffix}@example.com",
        role=UserRole.CUSTOMER,
        password_hash=hash_password("CustPass!123"),
    )
    session.add(user)
    session.flush()

    ticket = Ticket(
        id=uuid.uuid4(),
        customer_id=user.id,
        request_id=f"req-t43-{suffix}",
        subject="Delayed order refund",
        body_redacted="Order delayed beyond 10 days.",
        status=TicketStatus.TRIAGED,
        version=2,
        idempotency_key=f"idem-t43-{suffix}",
    )
    session.add(ticket)
    session.flush()
    return ticket


def test_postgres_grounded_and_abstention_drafts_persist_with_audit(
    db_session: Session,
) -> None:
    """Persist grounded and abstained drafts in `ticket_drafts` with `audit_logs`."""
    suffix_ok = uuid.uuid4().hex[:8]
    ticket_ok = _create_triaged_ticket(db_session, suffix_ok)

    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        doc_id="refund-policy",
        document_title="Refund Policy",
        doc_version="v3",
        similarity=0.92,
        distance=0.08,
        content="Delayed orders qualify for a full refund within 30 days.",
        metadata={"category": "refunds"},
    )
    rag_ok = RAGRetrievalResult(
        chunks=(chunk,),
        context_flag=ContextFlag.OK,
        top_k=4,
        similarity_threshold=0.72,
        doc_version="v3",
        top_similarity=0.92,
        cited_chunk_ids=(str(chunk.chunk_id),),
        request_id=f"req-ok-{suffix_ok}",
        ticket_id=ticket_ok.id,
    )

    ticket_repo = TicketRepository(db_session)
    draft_repo = TicketDraftRepository(db_session)
    audit_repo = ImmutableAuditLogRepository(db_session)
    redactor = PIIRedactionService(enabled=True)
    transition_service = TicketTransitionService(
        ticket_repo=ticket_repo,
        audit_repo=audit_repo,
        pii_redactor=redactor,
    )
    service = ReplyDraftingService(
        llm_adapter=MockLLMAdapter(
            response_fn=lambda _req: (
                f"Per policy v3 [chunk:{chunk.chunk_id}], you qualify for a refund."
            )
        ),
        ticket_repo=ticket_repo,
        draft_repo=draft_repo,
        transition_service=transition_service,
        pii_redactor=redactor,
        prompt_version="draft-v1",
    )

    # SQLAlchemy `version_id_col` initializes new inserts at version=1; assert
    # against the persisted version instead of assuming manual override.
    initial_version = ticket_ok.version

    # Stale version fails without mutating ticket or inserting draft.
    with pytest.raises(OptimisticLockConflictError):
        service.draft_reply(
            ticket_id=ticket_ok.id,
            subject=ticket_ok.subject,
            body=ticket_ok.body_redacted,
            retrieval_result=rag_ok,
            request_id=f"req-stale-{suffix_ok}",
            expected_version=initial_version + 99,
        )

    outcome_ok = service.draft_reply(
        ticket_id=ticket_ok.id,
        subject=ticket_ok.subject,
        body=ticket_ok.body_redacted,
        retrieval_result=rag_ok,
        request_id=f"req-ok-{suffix_ok}",
        expected_version=initial_version,
    )
    assert outcome_ok.ticket.status == TicketStatus.DRAFT_READY
    assert outcome_ok.ticket.version == initial_version + 1

    saved_draft = draft_repo.get_latest_for_ticket(ticket_ok.id)
    assert saved_draft is not None
    assert saved_draft.context_flag == ContextFlag.OK
    assert saved_draft.cited_chunk_ids == [str(chunk.chunk_id)]
    assert saved_draft.prompt_version == "draft-v1"

    audits = audit_repo.list_by_ticket(ticket_ok.id)
    assert len(audits) == 1
    assert audits[0].from_status == "TRIAGED"
    assert audits[0].to_status == "DRAFT_READY"
    assert audits[0].request_id == f"req-ok-{suffix_ok}"

    # Abstention path against real PostgreSQL.
    suffix_abs = uuid.uuid4().hex[:8]
    ticket_abs = _create_triaged_ticket(db_session, suffix_abs)
    rag_abs = RAGRetrievalResult(
        chunks=(),
        context_flag=ContextFlag.INSUFFICIENT_CONTEXT,
        top_k=4,
        similarity_threshold=0.72,
        doc_version="v3",
        top_similarity=0.18,
        cited_chunk_ids=(),
        request_id=f"req-abs-{suffix_abs}",
        ticket_id=ticket_abs.id,
    )
    outcome_abs = service.draft_reply(
        ticket_id=ticket_abs.id,
        subject=ticket_abs.subject,
        body=ticket_abs.body_redacted,
        retrieval_result=rag_abs,
        request_id=f"req-abs-{suffix_abs}",
        expected_version=ticket_abs.version,
    )
    assert outcome_abs.ticket.status == TicketStatus.DRAFT_READY
    assert outcome_abs.is_abstention is True

    saved_abs = draft_repo.get_latest_for_ticket(ticket_abs.id)
    assert saved_abs is not None
    assert saved_abs.context_flag == ContextFlag.INSUFFICIENT_CONTEXT
    assert saved_abs.cited_chunk_ids == []
    assert saved_abs.prompt_version == "draft-v1"
