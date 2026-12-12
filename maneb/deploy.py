"""
Deploy the MANEB past-paper tutor and its chat app.

    python deploy.py                      # deploy (or redeploy) the agent, start it, create the chat app
    python deploy.py --input-price 3 --output-price 15   # also price the traced tokens

Run it from this folder, after ocr_pipeline.py and feature_pipeline.py. The agent runs
on the Claude login of the user who deploys it (the `claude_code_oauth_token` secret
Hopsworks keeps), or on an `ANTHROPIC_API_KEY` environment variable of the deployment.
"""

import argparse
import shutil
from pathlib import Path

import hopsworks
from hsml.resources import PredictorResources, Resources

HERE = Path(__file__).parent
NAME = "manebtutor"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # Prices per million tokens of the model agent.py runs (MANEB_MODEL, default the
    # `sonnet` alias). Left out, every traced turn costs 0.0: unpriced, not free.
    parser.add_argument("--input-price", type=float)
    parser.add_argument("--output-price", type=float)
    parser.add_argument("--no-chat-app", action="store_true")
    args = parser.parse_args()

    tracing = {"enabled": True}
    if args.input_price is not None and args.output_price is not None:
        tracing["input_token_price_per_million_tokens"] = args.input_price
        tracing["output_token_price_per_million_tokens"] = args.output_price

    project = hopsworks.login()
    agents = project.get_agent_serving()
    existed = agents.get_agent(NAME) is not None
    agent = agents.deploy_agent(
        entry=str(HERE / "agent.py"),
        name=NAME,
        requirements=str(HERE / "requirements.txt"),
        environment="maneb-agent",  # cloned from python-agent-pipeline on first deploy
        description="Tutor that answers MANEB (Malawi) past-paper questions from the scanned papers",
        framework="claude_agents",
        chat_config="hopsworks",
        tracing=tracing,
        # the embedding model (torch) is loaded in the pod: the default 1 GB is not enough
        resources=PredictorResources(
            num_instances=1,
            requests=Resources(cores=0.5, memory=2048, gpus=0),
            limits=Resources(cores=2, memory=4096, gpus=0),
        ),
    )
    if existed and agent.deployment.is_running():
        agent.restart()
    else:
        agent.start(await_running=900)
    print("Agent:", agent.url)

    if not args.no_chat_app:
        # The chat app runs from Resources/chat-apps/<app name>, which gets this
        # example's server (the exam page route) and page (the page viewer).
        app = agent.chat_app() or agent.create_chat_app()
        app = agent.customize_chat_app()
        folder = Path("/hopsfs/Resources/chat-apps") / app.name
        if folder.is_dir():  # in a Hopsworks terminal or job, where the project is mounted
            shutil.copy(HERE / "chat_app" / "server.mjs", folder / "server.mjs")
            shutil.copytree(HERE / "chat_app" / "web", folder / "web", dirs_exist_ok=True)
        else:
            dataset = project.get_dataset_api()
            base = f"Resources/chat-apps/{app.name}"
            dataset.upload(str(HERE / "chat_app" / "server.mjs"), base, overwrite=True)
            for name in ("main.jsx", "theme.css"):
                dataset.upload(str(HERE / "chat_app" / "web" / name), f"{base}/web", overwrite=True)
        app.redeploy()
        print("Chat app:", app.app_url)


if __name__ == "__main__":
    main()
