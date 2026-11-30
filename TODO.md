# To do

1. **Object permanence.** Keep a ball's identity (food or foe) and rough position after
   it leaves the view.
   - Why: 46 of 47 foe hits came from foes seen clearly a few frames before, then
     forgotten. Feature opacity fades by 0.6 per frame, so they were gone within about
     3 frames. They came back as an ambiguous edge.
   - See FINDINGS section 14.
2. **Strategy layer.** A slower layer on top of the others that learns long-run
   policies from outcomes per context, e.g. "don't sit at the walls or in corners".
   - Why: the agent now imagines blocked moves correctly, but still spends about 30%
     of its time at walls (16% of foes hit there vs 9% in the open).
   - Putting body nodes into the per-frame value hurt (place nodes became "being here
     is good"). The strategy layer needs longer windows and must compare against a
     baseline.
   - See FINDINGS section 14.
