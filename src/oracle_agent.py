import argparse
import threading
from queue import Queue

from agent.agent_loop import producer, consumer
from one_stage_agent import OneStageAgent


class OracleAgent(OneStageAgent):
    def build_query(self):
        oracle = []
        for answer_session_id in self.conversation.answer_session_ids:
            for session_id, session, date in zip(
                self.conversation.haystack_session_ids,
                self.conversation.haystack_sessions,
                self.conversation.haystack_dates,
            ):
                if session_id == answer_session_id:
                    session_str = "\n".join([f"{turn['role']}: {turn['content']}" for turn in session])
                    oracle.append(f"[Date: {date}]\n{session_str}")
        memories = "\n\n".join(oracle)
        return f"{super().build_query()}\n\nUse the supplied dialogue history as your memory evidence.\n\n{memories}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyp_file", type=str, required=True)
    parser.add_argument("--ref_file", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    queue = Queue(args.threads)

    # Create processes
    producer_process = threading.Thread(target=producer, args=(queue, args.hyp_file, args.ref_file, args.threads))
    consumers = []
    for _ in range(args.threads):
        consumers.append(threading.Thread(target=consumer, args=(OracleAgent, queue, args.hyp_file, args.model)))

    # Start processes
    producer_process.start()
    for consumer_process in consumers:
        consumer_process.start()

    # Join processes
    producer_process.join()
    for consumer_process in consumers:
        consumer_process.join()
