from service import answer_question

while True:
    print("\n\n-------------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n--------------------------------------")
    if question.strip().lower() == "q":
        break

    result = answer_question(question)
    print(result["answer"])