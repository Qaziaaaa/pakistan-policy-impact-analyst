import os
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import (
    create_engine,
    Column,
    String,
    Text,
    DateTime,
    Integer,
    ForeignKey
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

load_dotenv("backend/.env")

DATABASE_URL = os.getenv("DATABASE_URL").replace("postgresql://", "postgresql+psycopg2://")
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class UserProfile(Base):
    """Stores user persona, research domain, and saved preferences across sessions."""
    __tablename__ = "user_profiles"

    user_id = Column(String(100), primary_key=True)
    role = Column(String(100), default="General Researcher") # e.g. IMF Analyst, Student, Journalist
    preferred_topics = Column(Text, default="Macroeconomics, Inflation, Monetary Policy")
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    findings = relationship("ResearchFinding", back_populates="user", cascade="all, delete-orphan")

class ResearchFinding(Base):
    """Stores verified economic facts and conclusions saved by the research assistant."""
    __tablename__ = "research_findings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), ForeignKey("user_profiles.user_id"), nullable=False)
    topic = Column(String(200), nullable=False)
    finding = Column(Text, nullable=False)
    citation = Column(String(300), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("UserProfile", back_populates="findings")


class HumanReview(Base):
    """Stores human-in-the-loop review decisions for high-stakes policy findings."""
    __tablename__ = "human_reviews"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False)
    topic = Column(String(200), nullable=False)
    status = Column(String(40), nullable=False)  # "approved", "rejected", "needs_revision"
    reviewer_notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class ChatSession(Base):
    """Persistent chat session metadata (ChatGPT-style conversation threads)."""
    __tablename__ = "chat_sessions"

    session_id = Column(String(100), primary_key=True)
    user_id = Column(String(100), nullable=False, index=True)
    title = Column(String(200), nullable=False, default="New Research")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class ChatMessage(Base):
    """Persistent user and assistant messages within a chat session."""
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), ForeignKey("chat_sessions.session_id"), nullable=False, index=True)
    role = Column(String(20), nullable=False)  # "user" or "assistant"
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("ChatSession", back_populates="messages")


# Create tables
Base.metadata.create_all(bind=engine)

class LongTermMemory:
    """Helper API for agents to read and persist user context and findings."""
    def _get_session(self):
        return SessionLocal()

    def get_or_create_user(self, user_id: str, role: str = "Economic Analyst") -> UserProfile:
        with self._get_session() as db:
            user = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
            if not user:
                user = UserProfile(user_id=user_id, role=role)
                db.add(user)
                db.commit()
                db.refresh(user)
            return user

    def update_user_preferences(self, user_id: str, role: str = None, preferred_topics: str = None):
        with self._get_session() as db:
            user = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
            if not user:
                user = UserProfile(user_id=user_id, role=role or "Economic Analyst")
                db.add(user)
            if role:
                user.role = role
            if preferred_topics:
                user.preferred_topics = preferred_topics
            db.commit()
            db.refresh(user)
            return user

    def save_finding(self, user_id: str, topic: str, finding: str, citation: str = ""):
        with self._get_session() as db:
            user = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
            if not user:
                user = UserProfile(user_id=user_id, role="Economic Analyst")
                db.add(user)
                db.commit()

            entry = ResearchFinding(
                user_id=user_id,
                topic=topic,
                finding=finding,
                citation=citation
            )
            db.add(entry)
            db.commit()
            db.refresh(entry)
            return entry

    def get_user_memory_summary(self, user_id: str) -> str:
        """Returns a concise summary of user preferences and past findings for LLM context."""
        try:
            with self._get_session() as db:
                user = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
                if not user:
                    user = UserProfile(user_id=user_id, role="Economic Analyst")
                    db.add(user)
                    db.commit()
                    db.refresh(user)

                findings = db.query(ResearchFinding).filter(
                    ResearchFinding.user_id == user_id
                ).order_by(ResearchFinding.created_at.desc()).limit(5).all()

                summary = f"User Role: {user.role}\nPreferences: {user.preferred_topics}\n"
                if findings:
                    summary += "Past Saved Insights:\n"
                    for f in findings:
                        summary += f"- [{f.topic}]: {f.finding} (Ref: {f.citation})\n"
                return summary.strip()
        except Exception as e:
            return "User Role: Economic Analyst\nPreferences: Pakistan Macroeconomics"

    def search_previous_research(self, user_id: str, keyword: str, limit: int = 5) -> list[dict]:
        """Searches persistent PostgreSQL research_findings by keyword."""
        try:
            with self._get_session() as db:
                q = db.query(ResearchFinding).filter(ResearchFinding.user_id == user_id)
                if keyword and keyword.strip():
                    kw = f"%{keyword.strip()}%"
                    q = q.filter(
                        (ResearchFinding.topic.ilike(kw)) | (ResearchFinding.finding.ilike(kw))
                    )
                rows = q.order_by(ResearchFinding.created_at.desc()).limit(limit).all()
                return [
                    {
                        "id": r.id,
                        "topic": r.topic,
                        "finding": r.finding,
                        "citation": r.citation,
                        "created_at": r.created_at.isoformat() if r.created_at else None,
                    }
                    for r in rows
                ]
        except Exception:
            return []

    def submit_human_review(
        self, user_id: str, topic: str, status: str, reviewer_notes: str = ""
    ) -> dict:
        """Persists a human review decision in PostgreSQL."""
        with self._get_session() as db:
            review = HumanReview(
                user_id=user_id,
                topic=topic[:200],
                status=status,
                reviewer_notes=reviewer_notes,
            )
            db.add(review)
            db.commit()
            db.refresh(review)
            return {
                "id": review.id,
                "user_id": review.user_id,
                "topic": review.topic,
                "status": review.status,
                "reviewer_notes": review.reviewer_notes,
            }

    def list_human_reviews(self, user_id: str, limit: int = 10) -> list[dict]:
        try:
            with self._get_session() as db:
                rows = (
                    db.query(HumanReview)
                    .filter(HumanReview.user_id == user_id)
                    .order_by(HumanReview.created_at.desc())
                    .limit(limit)
                    .all()
                )
                return [
                    {
                        "id": r.id,
                        "topic": r.topic,
                        "status": r.status,
                        "reviewer_notes": r.reviewer_notes,
                        "created_at": r.created_at.isoformat() if r.created_at else None,
                    }
                    for r in rows
                ]
        except Exception:
            return []

    @staticmethod
    def compact_conversation_history(
        messages: list[dict], max_messages: int = 6, max_chars: int = 2400
    ) -> dict:
        """
        Compacts lengthy multi-turn conversation histories into a bounded summary
        + recent window so agent context never overflows.
        """
        if not messages:
            return {"compacted": False, "summary": "", "recent_messages": [], "original_count": 0}

        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        if len(messages) <= max_messages and total_chars <= max_chars:
            return {
                "compacted": False,
                "summary": "",
                "recent_messages": messages,
                "original_count": len(messages),
            }

        older = messages[:-max_messages] if len(messages) > max_messages else messages[:-2]
        recent = messages[len(older):]
        key_points = []
        for m in older:
            role = m.get("role", "user")
            content = str(m.get("content", "")).strip().replace("\n", " ")
            if content:
                key_points.append(f"[{role}]: {content[:140]}")

        compacted_summary = "Compacted Conversation Memory:\n" + "\n".join(key_points[-8:])
        return {
            "compacted": True,
            "summary": compacted_summary[:max_chars],
            "recent_messages": recent,
            "original_count": len(messages),
            "retained_count": len(recent),
        }

    def create_chat_session(self, user_id: str, title: str = "New Research", session_id: str = None) -> dict:
        import uuid
        sid = session_id or f"chat_{uuid.uuid4().hex[:12]}"
        with self._get_session() as db:
            sess = ChatSession(session_id=sid, user_id=user_id, title=(title or "New Research")[:180])
            db.add(sess)
            db.commit()
            db.refresh(sess)
            return {
                "session_id": sess.session_id,
                "user_id": sess.user_id,
                "title": sess.title,
                "created_at": sess.created_at.isoformat() if sess.created_at else None,
            }

    def list_chat_sessions(self, user_id: str, limit: int = 25) -> list[dict]:
        try:
            with self._get_session() as db:
                rows = (
                    db.query(ChatSession)
                    .filter(ChatSession.user_id == user_id)
                    .order_by(ChatSession.updated_at.desc())
                    .limit(limit)
                    .all()
                )
                return [
                    {
                        "session_id": r.session_id,
                        "user_id": r.user_id,
                        "title": r.title,
                        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
                    }
                    for r in rows
                ]
        except Exception:
            return []

    def add_chat_message(self, session_id: str, role: str, content: str, user_id: str = "analyst_qazi_01") -> dict:
        with self._get_session() as db:
            sess = db.query(ChatSession).filter(ChatSession.session_id == session_id).first()
            if not sess:
                title = content.strip()[:80] if role == "user" else "Research Session"
                sess = ChatSession(session_id=session_id, user_id=user_id, title=title)
                db.add(sess)
                db.flush()
            else:
                sess.updated_at = datetime.utcnow()
                if sess.title == "New Research" and role == "user" and content.strip():
                    sess.title = content.strip()[:80]

            msg = ChatMessage(session_id=session_id, role=role, content=content)
            db.add(msg)
            db.commit()
            db.refresh(msg)
            return {
                "id": msg.id,
                "session_id": msg.session_id,
                "role": msg.role,
                "content": msg.content,
                "created_at": msg.created_at.isoformat() if msg.created_at else None,
            }

    def get_chat_messages(self, session_id: str, limit: int = 50) -> list[dict]:
        try:
            with self._get_session() as db:
                rows = (
                    db.query(ChatMessage)
                    .filter(ChatMessage.session_id == session_id)
                    .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
                    .limit(limit)
                    .all()
                )
                return [
                    {
                        "id": r.id,
                        "session_id": r.session_id,
                        "role": r.role,
                        "content": r.content,
                        "created_at": r.created_at.isoformat() if r.created_at else None,
                    }
                    for r in rows
                ]
        except Exception:
            return []

    def delete_chat_session(self, session_id: str) -> bool:
        try:
            with self._get_session() as db:
                sess = db.query(ChatSession).filter(ChatSession.session_id == session_id).first()
                if not sess:
                    return False
                db.delete(sess)
                db.commit()
                return True
        except Exception:
            return False

    def close(self):
        pass

if __name__ == "__main__":
    memory = LongTermMemory()
    test_user_id = "analyst_qazi_01"

    print(f"🧠 Testing Long-Term Memory for '{test_user_id}'...")
    memory.update_user_preferences(
        user_id=test_user_id,
        role="Senior Macroeconomic Strategist",
        preferred_topics="Inflation, SBP Policy Rates, Debt Servicing"
    )

    memory.save_finding(
        user_id=test_user_id,
        topic="Inflation FY24",
        finding="Headline CPI dropped from 38% in May 2023 to 11.8% in May 2024.",
        citation="Pakistan Economic Survey 2023-24, Page 1"
    )

    context = memory.get_user_memory_summary(test_user_id)
    print("\n✅ Retrieved Long-Term Memory Context:\n" + "="*40)
    print(context)
    print("="*40)
    memory.close()
