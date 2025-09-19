"""
3000skills_assessor.py
----------------------
assesses question-level and session-level answers using various functions using LLMs prompts
LLM vendor: openAI
public version for 3000skills-LLM git repo, not full script
date 19/9/25
author:Edouard Chabrol

"""


#0----List of trusted domains ------------------------

# Domains approved for written resource hints
TRUSTED_DOMAINS = [
    # Official Documentation & Core Resources
    "docs.python.org",
    "pypi.org",
    "pytorch.org",
    "tensorflow.org",
    "scikit-learn.org",
    "pandas.pydata.org",
    "numpy.org",
    "keras.io", 

    # AI Research & Conference Proceedings
    "arxiv.org",
    "neurips.cc",
    "icml.cc",
    "www.aclweb.org",
    "cv-foundation.org",
    "jmlr.org",
    "distill.pub",

    # Major Tech Company AI/ML Blogs
    "openai.com",
    "deepmind.google",
    "ai.meta.com",
    "research.google",
    "aws.amazon.com",
    "developer.nvidia.com",
    "cloud.google.com",
    "azure.microsoft.com",
    "docs.mistral.ai",

    # Influential Individual & Community Blogs
    "oneusefulthing.org",
    "karpathy.ai",
    "jalammar.github.io",
    "colah.github.io",
    "ruder.io",
    "lilianweng.github.io",
    "machinelearningmastery.com",
    "sebastianraschka.com",
    "www.gwern.net",
    "ericmatthes.github.io",
    "realpython.com",
    "towardsdatascience.com",
    "fast.ai",
    "www.kdnuggets.com",
    "www.andrewng.org",

    # Scientific, Business & Tech Publications
    "www.nature.com",
    "www.scientificamerican.com",
    "www.quantamagazine.org",
    "www.technologyreview.com",
    "www.wired.com",
    "www.ft.com",
    "www.economist.com",
    "hbr.org",
    "www.mckinsey.com",
    "www.forbes.com",
    "sloanreview.mit.edu"
]

NOGO_PAGES = [
    # Official Documentation & Core Resources
    "https://aws.amazon.com/about-aws/our-impact/scholars/",
    
]
#---- core functions --------------------------


#1---- Code assessment with LLM prompt --- 

def assess_code_runs(session_id: str, question_id: int) -> bool:
    db = SessionLocal()
    try:
        qa_result = (
            db.query(QBank.question, Answer.answer_text)
              .join(Answer, QBank.id == Answer.question_id)
              .filter(Answer.session_id == session_id,
                      Answer.question_id == question_id)
              .first()
        )
    finally:
        db.close()

    if not qa_result:
        return False

    _, answer = qa_result

    prompt = f"""
You are a senior Python developer acting as a linter.

TASK:
1. Treat the student answer as **Python** and ignore anything else.
2. Simulate `ast.parse()` on that code.
3. If it parses without SyntaxError, respond ONLY with JSON:
   {{ "code_runs": true }}
4. Otherwise respond ONLY with JSON:
   {{ "code_runs": false }}

Student answer:

```python
{answer}
```
"""
    print("Prompt to LLM:", repr(prompt)) #for debugging only

    try:
        response = client.chat.completions.create(
            model="gpt-4.1",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        # `response_format=json_object` guarantees pure JSON in content
        content = response.choices[0].message.content
        result_json = json.loads(content)
        ran = bool(result_json.get("code_runs", False))
    except Exception as e:
        logger.warning("Unable to parse code_runs JSON: %s", e, exc_info=True)
        ran = False  # default safe value

    # Store result in DB
    db = SessionLocal()
    try:
        db.query(Answer).filter(
            Answer.session_id == session_id,
            Answer.question_id == question_id
        ).update({"code_runs": int(ran)})
        db.commit()
    except SQLAlchemyError as e:
        logger.error("Database error updating code_runs: %s", e, exc_info=True)
        raise
    finally:
        db.close()

    return ran

#2---- Question level Logic assessment with LLM prompt--- 

def assess_logic_score(session_id: str, question_id: int) -> int:
    db = SessionLocal()
    try:
        qa_result = db.query(QBank.question, Answer.answer_text).join(Answer, QBank.id == Answer.question_id).filter(
            Answer.session_id == session_id,
            Answer.question_id == question_id
        ).first()
    finally:
        db.close()

    if not qa_result:
        return 0

    question, answer = qa_result

    prompt = f"""

You are an experienced developer and technologist. A less experienced team-mate (the learner) has submitted code.     
Evaluate the following code for logic accuracy: correct use of concepts, thinking, algorithm, structures, usage keywords and relevance to {question}.
Rate from 0 (completely wrong) to 100 (perfect logic). Your assessment must respect the following guidelines:
1) If the answer of the learner is accurate from a syntactic, lexicon stand-point, give it 25 points. For instance if the learner uses incorrect syntax, misspells words, you should grade accordingly, but not too harshly. 
2) If the answer of the learner is relevant to the question being asked, give it 25 points. By relevant we mean that the learner respects the instructions given to them. For instance, if the question instructs the learner to provide two examples but the learner provides 1, then you should give half of the grades. 
3) If learner uses the right concept/notions in their answer, give it 25 points. You should look at whether the learner provides concepts or notions that are consistent and associated with the question. 
4) If the learner shows “understanding” of the concepts being used, give it 25 points. By understanding, we mean using the concept in the right context, surrounded by the correct concepts in correct natural language or code syntax. 


Student's Answer:
{answer}

Respond ONLY with JSON: {{ "logic_score": <integer> }}
Do not include any extra text or formatting before or after the JSON.

"""

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        content = response.choices[0].message.content.strip()
        match = re.search(r'{\s*"logic_score"\s*:\s*\d+\s*}', content)
        if not match:
            raise ValueError("No valid JSON with logic_score found.")
        json_text = match.group(0)
        result = LogicScoreResult.model_validate_json(json_text)

        db = SessionLocal()
        try:
            db.query(Answer).filter(
                Answer.session_id == session_id,
                Answer.question_id == question_id
            ).update({"logic_score": result.logic_score})
            db.commit()
        except SQLAlchemyError as e:
            logger.error("Database error updating logic_score: %s", e, exc_info=True)
            raise
        finally:
            db.close()

        return result.logic_score
    except Exception as e:
        logger.error("Error parsing logic_score:", e, exc_info=True)
        return 0

#3---- question level qualitative assessment with LLM Prompt --- 

def stream_assessment_chunks(session_id: str, question_id: int):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.session_id == session_id).first()
        if not user:
            return {"error": "User session not found."}
        language = user.language

        qa_result = (
            db.query(QBank.question, QBank.requires_code, Answer.answer_text)
            .join(Answer, QBank.id == Answer.question_id)
            .filter(
                Answer.session_id == session_id,
                Answer.question_id == question_id
            )
            .first()
        )
        if not qa_result:
            return {"error": "Question or answer not found for this session."}
        question, requires_code, answer = qa_result
    except SQLAlchemyError as e:
        logger.error("Database error in stream_assessment_chunks initial fetch: %s", e, exc_info=True)
        return {"error": "Internal database error."}
    finally:
        db.close()

    schema_definition = json.dumps(Assessment.model_json_schema(), indent=2)

    if requires_code:
        prompt = f"""
You are a subject matter expert.
You are reviewing the answer to a question in {language}.
Write your assessment in {language}. Address the learner as "you".

Return ONLY valid JSON (no markdown, no commentary) with exactly these fields:
{{
  "feedback": "<max 100 words on what is correct + max 100 words on what is incorrect + max 50‑word hint to the right answer (e.g., 'An example of a correct answer for that question could be…') — do not include any code>",
  "code_example": "<raw Python only — no markdown fences, no commentary>"
}}

For structural reference, here is the exact JSON schema:

{schema_definition}

Question:
{question}

Student Answer:
{answer}
"""
    else:
        prompt = f"""
You are a subject matter expert.
You are reviewing the answer to a question in {language}.
Write your assessment in {language}. Address the learner as "you".

Return ONLY valid JSON (no markdown, no commentary) with exactly these fields:
{{
  "feedback": "<max 100 words on what is correct + max 100 words on what is incorrect + max 50‑word hint to the right answer (e.g., 'An example of a correct answer for that question could be…')>",
  "code_example": ""
}}

For structural reference, here is the exact JSON schema:

{schema_definition}

Question:
{question}

Student Answer:
{answer}
"""

    def generate_streamed_assessment():
        try:
            response = client.chat.completions.create(
                model="gpt-4.1",
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "You are a helpful, encouraging, positive programming test evaluator."},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
            )

            for chunk in response:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error("Streaming failed: %s", e, exc_info=True)
            yield "\n[Error occurred during streaming]"

    return generate_streamed_assessment()

#4---- session level score generator: learning mode, test mode --- 

def get_test_summary(session_id: str):

    db = SessionLocal()
    try:
        
        user = db.query(User).filter(User.session_id == session_id).first()
        if not user:
            return {"error": "User session not found."}
        language = user.language or ""
        level = user.level or ""
        # Robust minutes parser: accepts int, numeric strings, or strings like "15mins" / "15 mins"
        def _parse_minutes_val(val):
            try:
                if val is None:
                    return 0
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return int(val)
                s = str(val).strip()
                m = re.search(r"(\d+)", s)
                return int(m.group(1)) if m else 0
            except Exception:
                return 0

        duration = _parse_minutes_val(getattr(user, 'duration', None))
        if not duration:
            duration = _parse_minutes_val(getattr(user, 'time_length', None) or getattr(user, 'timeLength', None))

        wants_assessment = getattr(user, "wants_assessment", False) is True

  # ---------------------------------------------
  # LEARNING MODE (compute over all questions answered)
  # ---------------------------------------------
        if not wants_assessment:
            answers = db.query(Answer).filter(Answer.session_id == session_id).all()
            if not answers:
                return {"error": "No answers found for this session."}

            questions_answered = len(answers)

            # Compute averages, ignore None values
            code_runs_scores = [a.code_runs for a in answers if a.code_runs is not None]
            logic_scores = [a.logic_score for a in answers if a.logic_score is not None]
            explanation_scores = [a.explanation_score for a in answers if a.explanation_score is not None]

            def average(scores):
                return round(sum(scores) / len(scores)) if scores else None

            average_score_code_runs = average(code_runs_scores)
            average_score_logic_score = average(logic_scores)
            average_score_explanation_score = average(explanation_scores)

            # Overall: include only metrics that have a computed average
            present = [s for s in (
                average_score_code_runs,
                average_score_logic_score,
                average_score_explanation_score,
            ) if s is not None]
            average_score = round(sum(present) / len(present)) if present else 0

            # For output fields, coerce None to 0 to keep integers
            average_score_code_runs = average_score_code_runs or 0
            average_score_logic_score = average_score_logic_score or 0
            average_score_explanation_score = average_score_explanation_score or 0

            # Update user record
            user.questions_answered = questions_answered
            user.average_score = average_score
            user.average_score_code_runs = average_score_code_runs
            user.average_score_logic_score = average_score_logic_score
            user.average_score_explanation_score = average_score_explanation_score

            db.commit()

            return TestSummary(
                language=language,
                level=level,
                duration=duration,
                questions_answered=questions_answered,
                average_score=average_score,
                average_score_code_runs=average_score_code_runs,
                average_score_logic_score=average_score_logic_score,
                average_score_explanation_score=average_score_explanation_score,
            ).model_dump()

        # ---------------------------------------------
        # TEST MODE (assessment): compute over full form
        # ---------------------------------------------

        # Pull the prebuilt form (QuestionLog) for this session
        form_qids = [qid for (qid,) in db.query(QuestionLog.question_id)
                                   .filter(QuestionLog.session_id == session_id)
                                   .order_by(QuestionLog.question_index)
                                   .all()]
        if not form_qids:
            # Fallback: no form found — behave like learning mode
            answers = db.query(Answer).filter(Answer.session_id == session_id).all()
            if not answers:
                return {"error": "No answers found for this session."}
            questions_answered = len(answers)

            def average(scores):
                return round(sum(scores) / len(scores)) if scores else 0

            code_runs_scores = [a.code_runs for a in answers if a.code_runs is not None]
            logic_scores = [a.logic_score for a in answers if a.logic_score is not None]
            explanation_scores = [a.explanation_score for a in answers if a.explanation_score is not None]
            average_score_code_runs = average(code_runs_scores)
            average_score_logic_score = average(logic_scores)
            average_score_explanation_score = average(explanation_scores)
            average_score = round((average_score_code_runs + average_score_logic_score + average_score_explanation_score) / 3)

            user.questions_answered = questions_answered
            user.average_score = average_score
            user.average_score_code_runs = average_score_code_runs
            user.average_score_logic_score = average_score_logic_score
            user.average_score_explanation_score = average_score_explanation_score
            db.commit()

            return TestSummary(
                language=language,
                level=level,
                duration=duration,
                questions_answered=questions_answered,
                average_score=average_score,
                average_score_code_runs=average_score_code_runs,
                average_score_logic_score=average_score_logic_score,
                average_score_explanation_score=average_score_explanation_score,
            ).model_dump()

        # Map: question_id -> requires_code (only for qids in the form)
        req_code_map = {
            qid: rc for (qid, rc) in db.query(QBank.id, QBank.requires_code)
                                       .filter(QBank.id.in_(form_qids))
                                       .all()
        }

        # Pull all answers for this session once and index by question_id
        answers = db.query(Answer).filter(Answer.session_id == session_id).all()
        ans_by_qid = {a.question_id: a for a in answers}

        # Count answered among those in the form
        questions_answered = sum(1 for qid in form_qids if qid in ans_by_qid)

        # Build full-length score lists for averaging across the form
        logic_scores_all = []
        explanation_scores_all = []
        code_runs_scores_all = []  # only for requires_code questions

        for qid in form_qids:
            a = ans_by_qid.get(qid)
            # a) unanswered → zeros
            logic_scores_all.append(int(a.logic_score) if (a and a.logic_score is not None) else 0)
            explanation_scores_all.append(int(a.explanation_score) if (a and a.explanation_score is not None) else 0)
            # b) code_runs only for questions that require code
            if req_code_map.get(qid):
                code_runs_scores_all.append(int(a.code_runs) if (a and a.code_runs is not None) else 0)

        # For logic/explanation: denominator is total questions in form
        total_form = len(form_qids)
        # For code_runs: denominator is number of code-required questions in form
        total_code_required = sum(1 for qid in form_qids if req_code_map.get(qid))

        def average(scores, denom):
            return round(sum(scores) / denom) if denom > 0 else None

        average_score_logic_score = average(logic_scores_all, total_form) if total_form > 0 else None
        average_score_explanation_score = average(explanation_scores_all, total_form) if total_form > 0 else None
        average_score_code_runs = average(code_runs_scores_all, total_code_required) if total_code_required > 0 else None

        # Overall: include only metrics that have an applicable denominator
        present = [s for s in (
            average_score_code_runs,
            average_score_logic_score,
            average_score_explanation_score,
        ) if s is not None]
        average_score = round(sum(present) / len(present)) if present else 0

        # For output fields, coerce None to 0 to keep integers
        average_score_code_runs = average_score_code_runs or 0
        average_score_logic_score = average_score_logic_score or 0
        average_score_explanation_score = average_score_explanation_score or 0

        # Update user record (no DB writes to individual Answer rows)
        user.questions_answered = questions_answered
        user.average_score = average_score
        user.average_score_code_runs = average_score_code_runs
        user.average_score_logic_score = average_score_logic_score
        user.average_score_explanation_score = average_score_explanation_score

        db.commit()

        return TestSummary(
            language=language,
            level=level,
            duration=duration,
            questions_answered=questions_answered,
            average_score=average_score,
            average_score_code_runs=average_score_code_runs,
            average_score_logic_score=average_score_logic_score,
            average_score_explanation_score=average_score_explanation_score,
        ).model_dump()
    except SQLAlchemyError as e:
        logger.error("Database error in get_test_summary: %s", e, exc_info=True)
        return {"error": "Internal database error."}
    finally:
        db.close()
    
#5---- test/session level feedback generator : highlights qualities with LLM prompt --- 

def generate_feedback_good(session_id: str):
    db = SessionLocal()
    try:
        # Get language from users table
        user = db.query(User).filter(User.session_id == session_id).first()
        if not user:
            return {"error": "User session not found."}
        language = user.language

        # Get all relevant answers and questions via joins
        records = (
            db.query(QBank.question, QBank.topic, Answer.answer_text, Answer.score, Answer.assessment_comment)
            .join(QuestionLog, QuestionLog.question_id == QBank.id)
            .join(Answer, (Answer.question_id == QuestionLog.question_id) & (Answer.session_id == QuestionLog.session_id))
            .filter(QuestionLog.session_id == session_id)
            .order_by(QuestionLog.question_index)
            .all()
        )

        if not records:
            return {"error": "No questions found for this session."}

        # Build the prompt for overall feedback
        prompt_parts = []
        for idx, (question, topic, answer_text, score, assessment_comment) in enumerate(records, 1):
            prompt_parts.append(
                f"Question {idx} (Topic: {topic}): {question}\nAnswer: {answer_text}\nScore: {score}%\nAssessment: {assessment_comment}\n"
            )
        prompt_text = "\n".join(prompt_parts)

        overall_prompt = f"""
You are an encouraging and thoughtful test evaluator/grader. The user has completed a test in {language}. Below are their questions, answers, scores, and your previous assessments.

{prompt_text}

Please provide thoughtful, overall feedback about what the user has done well in a concise and factual manner in less than 50 words and in {language}. Use "you" when referring to the learner. (do not add commentary or change headers):
Start paragraph with a sentence like "Here is what you have done well:" in **bold**
Provide 3 or 4 short recommendations, each on its own line, without a bullet point or new line at the start. Only include the sentence text. Example:
Recommendation 1 text
Recommendation 2 text
Recommendation 3 text
"""

        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a helpful, encouraging, positive programming test evaluator"},
                {"role": "user", "content": overall_prompt}
            ]
        )

        if not response or not response.choices or not response.choices[0].message:
            return {"error": "Invalid response from OpenAI API"}

        content = response.choices[0].message.content

        user.feedback_good = content
        db.commit()

        return FeedbackGood(feedback_good=content).model_dump()
    except SQLAlchemyError as e:
        logger.error("Database error in generate_feedback_good: %s", e, exc_info=True)
        return {"error": "Internal database error."}
    finally:
        db.close()

#6---- test/session level feedback generator : highlights areas of improvement with LLM prompt --- 

def generate_feedback_improvement(session_id: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.session_id == session_id).first()
        if not user:
            return {"error": "User session not found."}
        language = user.language

        records = (
            db.query(QBank.question, QBank.topic, Answer.answer_text, Answer.score, Answer.assessment_comment)
            .join(QuestionLog, QuestionLog.question_id == QBank.id)
            .join(Answer, (Answer.question_id == QuestionLog.question_id) & (Answer.session_id == QuestionLog.session_id))
            .filter(QuestionLog.session_id == session_id)
            .order_by(QuestionLog.question_index)
            .all()
        )

        if not records:
            return {"error": "No questions found for this session."}

        prompt_parts = []
        for idx, (question, topic, answer_text, score, assessment_comment) in enumerate(records, 1):
            prompt_parts.append(f"Question {idx} (Topic: {topic}): {question}\nAnswer: {answer_text}\nScore: {score}%\nAssessment: {assessment_comment}\n")

        prompt_text = "\n".join(prompt_parts)

        overall_prompt = f"""
You are an encouraging and thoughtful test evaluator/grader. The user has completed a test in {language}. Below are their questions, answers, scores, and your previous assessments.

{prompt_text}

Please provide overall, thoughtful feedback about what they could have done better in a concise and factual manner in less than 100 words and in {language}. Use "you" when referring to the learner. (do not add commentary or change headers):
Start paragraph with a sentence like "Here is what you could have done better:" in **bold**
Provide 3 or 4 short recommendations, each on its own line, without a bullet point or new line at the start. Only include the sentence text. Example:
Recommendation 1 text
Recommendation 2 text
Recommendation 3 text
"""

        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a helpful, encouraging, positive programming test evaluator"},
                {"role": "user", "content": overall_prompt}
            ]
        )

        if not response or not response.choices or not response.choices[0].message:
            return {"error": "Invalid response from OpenAI API"}

        content = response.choices[0].message.content
        user.feedback_improvement = content
        db.commit()

        return FeedbackImprovement(feedback_improvement=content).model_dump()
    except SQLAlchemyError as e:
        logger.error("Database error in generate_feedback_improvement: %s", e, exc_info=True)
        return {"error": "Internal database error."}
    finally:
        db.close()


#7---- test/session level feedback generator : offer vetted URLs of reputable online resources for the learner to consult ---

def generate_feedback_recommendations(session_id: str):
    db = SessionLocal()
    try:
        # Get language from users table
        user = db.query(User).filter(User.session_id == session_id).first()
        if not user:
            return {"error": "User session not found."}
        language = user.language

        # Get all questions, topics, answers, scores, and assessment comments for the session
        records = (
            db.query(QBank.question, QBank.topic, Answer.answer_text, Answer.score, Answer.assessment_comment)
            .join(QuestionLog, QuestionLog.question_id == QBank.id)
            .join(Answer, (Answer.question_id == QuestionLog.question_id) & (Answer.session_id == QuestionLog.session_id))
            .filter(QuestionLog.session_id == session_id)
            .order_by(QuestionLog.question_index)
            .all()
        )

        if not records:
            return {"error": "No questions found for this session."}

        # Build the prompt for overall feedback
        prompt_parts = []
        for idx, (question, topic, answer_text, score, assessment_comment) in enumerate(records, 1):
            prompt_parts.append(f"Question {idx} (Topic: {topic}): {question}\nAnswer: {answer_text}\nScore: {score}%\nAssessment: {assessment_comment}\n")

        prompt_text = "\n".join(prompt_parts)

        overall_prompt = f"""
You are an encouraging and thoughtful evaluator. The learner completed a test in {language}. Below are their questions, their answers, the numeric scores, and brief assessments.

{prompt_text}

TASK (strict format):
- Produce **exactly 2 concise recommendations** directly relevant to {prompt_text}. Do not stray. 
- Prefer trusted, authoritative sources (official docs, Real Python, etc.). 
- Prefer domains listed in {TRUSTED_DOMAINS}. Do not produce pages listed in {NOGO_PAGES}.
- **Recency:** Prefer resources published/updated in **2024–2025**; avoid obviously outdated pages.
- **Diversity:** Each recommendation must link to a **different domain** (no duplicates) and a **different URL**.
- Keep each recommendation on **one line**; do **not** add headers or commentary.
- Write in {language}. Address the learner as "you".
- Do **not** invent URLs. If no suitable URL is found, omit that recommendation.
- Each line starts with new line (one line per recommendation).
- Start paragraph with a sentence like "you can visit the following selection of resource or visit our top resources for learner page" in **bold**
"""

        # Use the Responses API with the built-in web search tool
        resp = client.responses.create(
            model="gpt-4.1",
            tools=[{"type": "web_search"}],
            input=[
                {"role": "system", "content": "You are a helpful, encouraging, positive programming test evaluator."},
                {"role": "user", "content": overall_prompt},
            ],
            temperature=0,
        )

        # Prefer the convenience accessor output_text; fallback to a safe parse
        try:
            content = resp.output_text
        except Exception:
            # Fallback: join any text items in the output
            content = ""
            try:
                for item in getattr(resp, "output", []) or []:
                    if getattr(item, "type", "") == "message":
                        parts = getattr(item, "content", []) or []
                        for p in parts:
                            if isinstance(p, dict) and p.get("type") == "output_text":
                                content += p.get("text", "")
            except Exception:
                pass

        if not content:
            return {"error": "Invalid response from OpenAI Responses API"}

        # --- Harden output quickly: enforce trusted, distinct domains/URLs; minimal backfill ---
        def _first_https_url(s: str) -> str | None:
            m = re.search(r"https://[^\s)]+", s)
            return m.group(0) if m else None

        def _domain(url: str) -> str:
            try:
                return urllib.parse.urlparse(url).netloc
            except Exception:
                return ""

        def _is_trusted(url: str) -> bool:
            d = _domain(url)
            return d in TRUSTED_DOMAINS and url.startswith("https://")

        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        used_urls: set[str] = set()
        used_domains: set[str] = set()
        cleaned: list[str] = []

        TARGET = 2

        # 1) First pass: require trusted + live + unique (re-introduce liveness check)
        for ln in lines:
            url = _first_https_url(ln)
            if not url or not _is_trusted(url):
                continue
            dom = _domain(url)
            if url in used_urls or dom in used_domains:
                continue
            # liveness check (fast GET, 2s)
            if not _url_is_live(url):
                continue
            cleaned.append("• " + ln.lstrip("•-* ").strip())
            used_urls.add(url)
            used_domains.add(dom)
            if len(cleaned) >= TARGET:
                break

        # 2) Backfill missing slots (at most TARGET) with one quick programmable search per needed slot
        need = TARGET - len(cleaned)
        if need > 0:
            queries: list[str] = []
            try:
                for q, t, a, s, c in records:
                    if t and str(t) not in queries:
                        queries.append(str(t) + " 2025")
                    if q and str(q) not in queries:
                        queries.append(str(q) + " 2025")
            except Exception:
                pass
            if not queries:
                queries = ["python tutorial 2025"]

            added = 0
            for q in queries:
                if added >= need:
                    break
                hint = _google_search_resource(q)
                if not hint:
                    continue
                url = hint.url
                dom = _domain(url)
                if (url in used_urls) or (dom in used_domains):
                    continue
                # liveness only for backfill to keep latency down
                if not _url_is_live(url):
                    continue
                cleaned.append(f"• {hint.title} {url}")
                used_urls.add(url)
                used_domains.add(dom)
                added += 1

        cleaned = cleaned[:TARGET]
        final_text = "\n".join(cleaned)

        user.feedback_recommendations = final_text
        db.commit()

        return FeedbackRecommendations(feedback_recommendations=final_text).model_dump()
    except SQLAlchemyError as e:
        logger.error("Database error in generate_feedback_recommendations: %s", e, exc_info=True)
        return {"error": "Internal database error."}
    finally:
        db.close()