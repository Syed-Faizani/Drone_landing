Drone landing project: how to use these folders

1. Part_A_Environment, Part_B_DQN, Part_C_Deployment_Monitoring: one folder per member.
   Each folder already has the right paths (src/, docs/, logs/, ...).
   Copy ONLY your folder's contents into your clone of the GitHub repo.
2. Shared_Setup: README, requirements, .gitignore and TEAMWORK.md (git commands).
   One person adds these once.
3. To run the whole project, merge all parts into one folder first:
   the code in one part imports files from the others (e.g. train.py needs env.py).
Follow TEAMWORK.md for the commit steps.
