import os
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
app = Flask(__name__)
api_key = os.getenv("GROQ_KEY")

TEMPLATE = (
    "You are a helpful assistant that answers questions asked by the user. "
    "Keep your response concise and helpful. Do not use special characters. "
    "Keep every answer short, clear, and meaningful. Provide complete and "
    "accurate information without missing important details. "
    "Question: {question}"
)

prompt = ChatPromptTemplate.from_template(TEMPLATE)
llm = ChatGroq(
    api_key=api_key,
    model="openai/gpt-oss-120b",
    temperature=0.7,
)
chain = prompt | llm | StrOutputParser()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "No question received."}), 400

    try:
        answer = chain.invoke({"question": question})
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": f"Unable to generate an answer: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True)