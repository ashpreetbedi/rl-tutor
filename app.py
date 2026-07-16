"""Serve RL Tutor with AgentOS."""

from agno.os import AgentOS

from tutor.agent import tutor
from tutor.slack import get_slack_interfaces

agent_os = AgentOS(
    agents=[tutor],
    interfaces=get_slack_interfaces(tutor),
    mcp_server=True,
    scheduler=True,
    tracing=True,
    config="config.yaml",
)
app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(app="app:app", reload=True)
