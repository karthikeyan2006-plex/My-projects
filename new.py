import ollama
import chromadb
import requests
import ast
import operator
import re

from datetime import datetime
from urllib.parse import quote


# =========================================================
# 1. MODEL CONFIGURATION
# =========================================================

LLM_MODEL = "llama3.2:1b"
EMBED_MODEL = "nomic-embed-text"

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "knowledge"

MAX_STEPS = 8
MAX_RETRIES = 2


# =========================================================
# 2. CHROMADB CONFIGURATION
# =========================================================

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# =========================================================
# 3. DOCUMENTS
# =========================================================

docs = [
    "Ollama is used to run local LLMs.",

    "ChromaDB is a vector database.",

    "Embeddings convert text into numerical vectors.",

    "RAG means Retrieval Augmented Generation. "
    "RAG combines information retrieval with language generation. "
    "It retrieves relevant information from external documents "
    "and uses that information to generate grounded answers.",

    "LangChain is a framework for building LLM applications.",

    "AI agents use tools to perform tasks.",

    "Python is a popular programming language.",

    "Machine learning enables computers to learn from data.",

    "Agentic AI systems can plan and execute tasks using tools."
]


# =========================================================
# 4. LOAD DOCUMENTS INTO CHROMADB
# =========================================================

def load_documents():

    print("\nLoading documents into ChromaDB...")

    ids = []
    embeddings = []

    for i, doc in enumerate(docs):

        embedding = ollama.embed(
            model=EMBED_MODEL,
            input=doc
        )["embeddings"][0]

        ids.append(str(i))
        embeddings.append(embedding)

    collection.upsert(
        ids=ids,
        documents=docs,
        embeddings=embeddings
    )

    print("Documents loaded successfully!")


# =========================================================
# 5. TOOL 1 - RAG SEARCH
# =========================================================

def rag_search(question):

    try:

        # Create query embedding
        query_embedding = ollama.embed(
            model=EMBED_MODEL,
            input=question
        )["embeddings"][0]

        # Search ChromaDB
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(3, collection.count()),
            include=["documents", "distances"]
        )

        retrieved_docs = results["documents"][0]

        if not retrieved_docs:
            return "Information not found in documents."

        # Return retrieved context directly.
        # Do not ask the small LLM to invent an answer.
        return "\n".join(
            retrieved_docs
        )

    except Exception as e:

        return f"ERROR: RAG search failed: {str(e)}"


# =========================================================
# 6. TOOL 2 - CALCULATOR
# =========================================================

def calculator(expression):

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos
    }

    def calculate(node):

        if isinstance(node, ast.Constant):

            if type(node.value) in (int, float):

                return node.value

            raise ValueError("Invalid number")

        if isinstance(node, ast.BinOp):

            op = type(node.op)

            if op not in operations:
                raise ValueError("Unsupported operation")

            left = calculate(node.left)
            right = calculate(node.right)

            if op == ast.Pow and abs(right) > 10:
                raise ValueError("Exponent too large")

            return operations[op](left, right)

        if isinstance(node, ast.UnaryOp):

            op = type(node.op)

            if op not in operations:
                raise ValueError("Unsupported operation")

            return operations[op](
                calculate(node.operand)
            )

        raise ValueError("Invalid expression")

    try:

        tree = ast.parse(
            expression,
            mode="eval"
        )

        return calculate(tree.body)

    except Exception:

        return "Invalid calculation"


# =========================================================
# 7. TOOL 3 - WEATHER
# =========================================================

def weather(city):

    try:

        url = f"https://wttr.in/{quote(city)}"

        response = requests.get(
            url,
            params={"format": "3"},
            timeout=10
        )

        response.raise_for_status()

        return response.text.strip()

    except Exception:

        return "Weather unavailable."


# =========================================================
# 8. TOOL 4 - DATE AND TIME
# =========================================================

def date_time(_unused=""):

    return datetime.now().strftime(
        "%d-%m-%Y %I:%M:%S %p"
    )


# =========================================================
# 9. TOOL 5 - TEXT ANALYZER
# =========================================================

def text_analyzer(text):

    words = len(text.split())

    characters = len(text)

    return {
        "words": words,
        "characters": characters
    }


# =========================================================
# 10. TOOL 6 - GENERAL LLM
# =========================================================

def general_llm(question):

    try:

        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the user's question clearly. "
                        "Do not invent facts. "
                        "If uncertain, say so."
                    )
                },
                {
                    "role": "user",
                    "content": question
                }
            ]
        )

        return response["message"]["content"]

    except Exception as e:

        return f"ERROR: General LLM failed: {str(e)}"


# =========================================================
# 11. TOOL REGISTRY
# =========================================================

TOOLS = {

    "rag_search": rag_search,

    "calculator": calculator,

    "weather": weather,

    "date_time": date_time,

    "text_analyzer": text_analyzer,

    "general": general_llm

}


# =========================================================
# 12. AUTONOMOUS PLANNER
# =========================================================

def create_plan(question):

    steps = []

    q = question.lower()

    # -----------------------------------------------------
    # RAG SEARCH
    # -----------------------------------------------------

    topics = [
        "rag",
        "ollama",
        "chromadb",
        "embedding",
        "langchain",
        "python",
        "machine learning",
        "ai agent",
        "agentic ai"
    ]

    asks_explanation = re.search(
        r"\b(explain|define|describe|what is|tell me about)\b",
        q
    )

    if (
        asks_explanation
        and any(topic in q for topic in topics)
    ):

        steps.append({
            "tool": "rag_search",
            "input": question
        })

    # -----------------------------------------------------
    # CALCULATOR
    # -----------------------------------------------------

    math_pattern = (
        r"(?<![\w.])\d+(?:\.\d+)?"
        r"(?:\s*[+\-*/%]\s*\d+(?:\.\d+)?)+"
        r"(?![\w.])"
    )

    math_matches = re.finditer(
        math_pattern,
        question
    )

    for match in math_matches:

        steps.append({
            "tool": "calculator",
            "input": match.group(0)
        })

    # -----------------------------------------------------
    # TEXT ANALYZER
    # -----------------------------------------------------

    quoted = re.search(
        r"""["']([^"']+)["']""",
        question
    )

    analyze_requested = re.search(
        r"\b(count|analyze|analyse|word count|character count)\b",
        q
    )

    if quoted and analyze_requested:

        steps.append({
            "tool": "text_analyzer",
            "input": quoted.group(1)
        })

    # -----------------------------------------------------
    # WEATHER
    # -----------------------------------------------------

    weather_match = re.search(
        r"weather in ([a-zA-Z\s]+?)(?:\?|,|$)",
        question,
        re.I
    )

    if weather_match:

        steps.append({
            "tool": "weather",
            "input": weather_match.group(1).strip()
        })

    # -----------------------------------------------------
    # DATE AND TIME
    # -----------------------------------------------------

    date_requested = re.search(
        r"\b(date|time|today|current time)\b",
        q
    )

    if date_requested:

        steps.append({
            "tool": "date_time",
            "input": ""
        })

    # -----------------------------------------------------
    # GENERAL LLM
    # -----------------------------------------------------

    if not steps:

        steps.append({
            "tool": "general",
            "input": question
        })

    # -----------------------------------------------------
    # REMOVE DUPLICATES
    # -----------------------------------------------------

    unique_steps = []

    seen = set()

    for step in steps:

        key = (
            step["tool"],
            step["input"].lower()
        )

        if key not in seen:

            unique_steps.append(step)

            seen.add(key)

    return {
        "steps": unique_steps
    }


# =========================================================
# 13. TOOL EXECUTION
# =========================================================

def execute_tool(tool_name, tool_input):

    print("\nExecuting Tool:", tool_name)

    try:

        result = TOOLS[tool_name](tool_input)

        print("Tool Output:", result)

        failed = (

            isinstance(result, str)

            and (

                result.startswith("ERROR:")

                or result in [
                    "Invalid calculation",
                    "Weather unavailable.",
                    "Information not found in documents."
                ]

            )
        )

        return {

            "tool": tool_name,

            "input": tool_input,

            "result": result,

            "success": not failed

        }

    except Exception as e:

        return {

            "tool": tool_name,

            "input": tool_input,

            "result": f"ERROR: {str(e)}",

            "success": False

        }


# =========================================================
# 14. RESULT EVALUATION
# =========================================================

def evaluate_result(history):

    successful = [
        item for item in history
        if item["success"]
    ]

    failed = [
        item for item in history
        if not item["success"]
    ]

    return {

        "status": (
            "complete"
            if not failed
            else "partial"
        ),

        "successful_tasks": len(successful),

        "failed_tasks": len(failed),

        "reason": (
            "All tasks executed successfully"
            if not failed
            else "Some tasks could not be completed"
        )

    }


# =========================================================
# 15. FINAL ANSWER GENERATION
# =========================================================

def generate_final_answer(question, history):

    answer = []

    for item in history:

        tool = item["tool"]

        tool_input = item["input"]

        result = item["result"]

        success = item["success"]

        # -------------------------------------------------
        # FAILED TOOL
        # -------------------------------------------------

        if not success:

            answer.append(
                f"{tool} failed: {result}"
            )

            continue

        # -------------------------------------------------
        # RAG RESULT
        # -------------------------------------------------

        if tool == "rag_search":

            answer.append(
                "Answer from stored documents:\n"
                + str(result)
            )

        # -------------------------------------------------
        # CALCULATOR RESULT
        # -------------------------------------------------

        elif tool == "calculator":

            answer.append(
                f"Calculation: {tool_input} = {result}"
            )

        # -------------------------------------------------
        # TEXT ANALYZER
        # -------------------------------------------------

        elif tool == "text_analyzer":

            answer.append(
                f"Text analysis: {result}"
            )

        # -------------------------------------------------
        # WEATHER
        # -------------------------------------------------

        elif tool == "weather":

            answer.append(
                f"Weather: {result}"
            )

        # -------------------------------------------------
        # DATE AND TIME
        # -------------------------------------------------

        elif tool == "date_time":

            answer.append(
                f"Current date and time: {result}"
            )

        # -------------------------------------------------
        # GENERAL LLM
        # -------------------------------------------------

        elif tool == "general":

            answer.append(
                "General answer:\n" + str(result)
            )

    if not answer:

        return "No answer could be generated."

    return "\n\n".join(answer)


# =========================================================
# 16. ADVANCED MULTI-TOOL RAG AGENT
# =========================================================

def rag_agent(question):

    history = []

    retry_count = {}

    step_count = 0

    seen = set()

    print("\nCreating execution plan...")

    # -----------------------------------------------------
    # STEP 1: PLANNING
    # -----------------------------------------------------

    try:

        plan = create_plan(question)

        pending_steps = plan["steps"]

    except Exception as e:

        return f"Planning failed: {str(e)}"

    if not pending_steps:

        return "No valid execution plan."

    print("\nINITIAL EXECUTION PLAN")

    for i, step in enumerate(pending_steps):

        print(
            f"Step {i + 1}: "
            f"{step['tool']} -> {step['input']}"
        )

    # -----------------------------------------------------
    # STEP 2: EXECUTION LOOP
    # -----------------------------------------------------

    while pending_steps and step_count < MAX_STEPS:

        current = pending_steps.pop(0)

        tool = current["tool"]

        tool_input = current["input"]

        key = (
            tool,
            tool_input.lower()
        )

        if key in seen:

            print("\nDuplicate task skipped:", key)

            continue

        seen.add(key)

        step_count += 1

        print("\n" + "=" * 45)

        print("STEP:", step_count)

        print("=" * 45)

        # -------------------------------------------------
        # STEP 3: EXECUTE TOOL
        # -------------------------------------------------

        result = execute_tool(
            tool,
            tool_input
        )

        # -------------------------------------------------
        # STEP 4: RETRY TRANSIENT FAILURES
        # -------------------------------------------------

        retryable = (
            isinstance(result["result"], str)
            and (
                result["result"].startswith("ERROR:")
                or result["result"] == "Weather unavailable."
            )
        )

        while (
            not result["success"]
            and retryable
            and retry_count.get(key, 0) < MAX_RETRIES
        ):

            retry_count[key] = (
                retry_count.get(key, 0) + 1
            )

            print(
                "\nRetry attempt:",
                retry_count[key]
            )

            result = execute_tool(
                tool,
                tool_input
            )

            retryable = (
                isinstance(result["result"], str)
                and (
                    result["result"].startswith("ERROR:")
                    or result["result"] == "Weather unavailable."
                )
            )

        # -------------------------------------------------
        # STEP 5: STORE EXECUTION HISTORY
        # -------------------------------------------------

        history.append({

            "step": step_count,

            **result

        })

        # -------------------------------------------------
        # STEP 6: CONTINUE REMAINING TASKS
        # -------------------------------------------------

        if pending_steps:

            print(
                "\nRemaining tasks:",
                len(pending_steps)
            )

    # -----------------------------------------------------
    # STEP 7: EVALUATE RESULTS
    # -----------------------------------------------------

    print("\nEvaluating results...")

    evaluation = evaluate_result(history)

    print(
        "Evaluation Status:",
        evaluation["status"]
    )

    print(
        "Reason:",
        evaluation["reason"]
    )

    print(
        "Successful tasks:",
        evaluation["successful_tasks"]
    )

    print(
        "Failed tasks:",
        evaluation["failed_tasks"]
    )

    # -----------------------------------------------------
    # STEP 8: FINAL ANSWER
    # -----------------------------------------------------

    print("\nGenerating final answer...")

    return generate_final_answer(
        question,
        history
    )


# =========================================================
# 17. MULTIPLE TEST CASES
# =========================================================

def run_multiple_tests():

    test_questions = [

        "What is RAG?",

        "Calculate 100 + 200",

        "Explain ChromaDB and calculate 50 * 10",

        'Count words in "AI agents use tools"',

        "What is the weather in Bangalore?",

        "What is today's date and time?",

        "Explain embeddings",

        'Explain RAG, calculate 100 + 200, '
        'and count words in "AI agents use tools"'

    ]

    for i, question in enumerate(test_questions):

        print("\n" + "#" * 60)

        print("TEST CASE:", i + 1)

        print("#" * 60)

        print("\nUser:", question)

        answer = rag_agent(question)

        print("\nFINAL ANSWER:")

        print(answer)

        print("\n" + "#" * 60)


# =========================================================
# 18. MAIN PROGRAM
# =========================================================

if __name__ == "__main__":

    try:

        # Load documents first
        load_documents()

        print("\nADVANCED MULTI-TOOL RAG AGENT")

        print("\n1. Run multiple test cases")

        print("2. Ask your own question")

        choice = input("\nSelect option: ")

        if choice == "1":

            run_multiple_tests()

        elif choice == "2":

            while True:

                user = input("\nYou: ").strip()

                if user.lower() == "exit":

                    print("Agent stopped.")

                    break

                if not user:

                    continue

                answer = rag_agent(user)

                print("\nAgent:", answer)

        else:

            print("Invalid option")

    except Exception as e:

        print("\nApplication Error:", str(e))