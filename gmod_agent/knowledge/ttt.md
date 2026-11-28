# TTT field guide

Facts come from the TTT gamemode source (Facepunch/garrysmod, gamemodes/terrortown) and this
player's key bindings. Items marked (vanilla) are TTT defaults that a server can change.

## Basics

Trouble in Terrorist Town is a social deduction shooter. At the start of each round some players
secretly become **Traitors** (about 25% by default); everyone else is **Innocent**, and with 8 or
more players some innocents become **Detectives** (about 13%), whose role is public.
- Innocents and Detectives win by killing all Traitors, or when the timer runs out.
- Traitors win by killing everyone who is not a Traitor.
- Nobody knows someone died until their body is found and searched. Only Traitors (and the
  dead and spectators) see such players as "Missing In Action" on the scoreboard; to everyone
  else they still look alive.
- Rounds have three phases. **Preparing** (30 s vanilla): no roles yet, everyone grabs weapons;
  damage doesn't count against you, but don't fight. **In progress**: roles are assigned and the
  round is live. **Round over** (30 s vanilla): the winner is announced and a round report shows.
- **HASTE MODE** (shown above the round timer): the round starts short (5 min vanilla) and every
  death adds time (30 s vanilla), which pressures the Traitors to keep killing. **OVERTIME** means
  the round is running on extra time.

## Roles

### Innocent (green role box)
You know nothing about anyone except Detectives. Stay alive, find bodies and search them, watch
who shoots whom, back up Detectives, and kill only proven Traitors or people attacking you.
Innocents can't open the shop (C does nothing during the round).

### Traitor (red role box)
At round start a popup lists your fellow Traitors. Traitors see a red **T** icon over teammates and
in the scoreboard. You start with 2 credits (vanilla) for the shop (C). Win by killing all
non-Traitors without being exposed: pick off isolated players, avoid witnesses, hide or burn
bodies, act innocent around others, and coordinate with teammates in team chat (U) or Traitor
voice (hold Shift while talking). Never shoot fellow Traitors. Credits also come from killing a
Detective, from the Traitor team killing enough innocents, and from unspent credits on the bodies
of dead Traitors or Detectives.

### Detective (blue role box, public role)
Everyone knows who the Detectives are, which makes you the Traitors' first target. You start with
body armor, a DNA scanner and 1 credit (vanilla). Search bodies (your searches show extra info,
such as the last person the victim saw), collect DNA, lead the innocents, and call out proven
Traitors. Detectives gain credits whenever a Traitor dies.

## Keys

| Key | Function |
|---|---|
| W A S D | move. There is no sprint: walk and run speed are the same. |
| Space / Ctrl | jump / crouch (hold ctrl to fit through vents and low gaps). Crouch jump: press Space, then hold Ctrl right after (never before) to clear higher ledges; not allowed in fights on this server |
| Ladders | look at the ladder and walk into it; look up and hold W to climb, look down to descend; jump to get off |
| Mouse1 / Mouse2 | fire / secondary fire (ironsights on most guns: better accuracy; crouching doesn't help) |
| R | reload |
| E | use: open doors, press map buttons (traitor traps), search bodies, pick up some items |
| Alt + E | search a body covertly, without confirming the death (useful for Traitors) |
| 1-9 / mouse wheel | weapon slots / cycle weapons; both open the weapon list (by default Mouse1 confirms the pick; `tap 1-9` does that for you) |
| Q | drop the current weapon (to swap for another one on the floor) |
| Z | drop ammo for the current weapon |
| V | switch between equipment items |
| C | Traitor/Detective shop during the round; between rounds it opens and closes the round report |
| B | radio/quickchat menu, then a number picks the message ("Yes", "I'm with X", "X is a Traitor!", ...). The message refers to whoever you look at. |
| Tab (hold) | scoreboard; while it is open the mouse cursor is free: click a living player's name to tag them FRIEND/SUSPECT/AVOID/KILL/MISSING, or a dead one to read search results |
| Y / U | public chat / team chat (Traitors: traitor-only chat) |
| X | push-to-talk voice (global) |
| Shift | as Traitor: hold to talk to Traitors only (with or without X); no effect on movement |
| F1 | TTT help and settings (tutorial, spectator-only toggle) |
| Numpad Enter | toggle the Disguiser if you own one |

## HUD

- Bottom left: role box (Innocent green / Traitor red / Detective blue / grey while Preparing or
  when the round is over), round timer with HASTE MODE or OVERTIME above it, health bar (red)
  and ammo bar (yellow, clip + reserve).
- Bottom right: weapon list by slot, shown for a few seconds after a number key or the mouse wheel;
  the highlighted entry is in your hands.
- Top right: game messages (body found and their role, round events). Red messages are for
  Traitors or Detectives and are important.
- Looking at a player shows their name, health (Healthy/Hurt/Wounded/Badly Wounded/Near Death),
  karma label, and any tag you gave them. A Disguiser hides this.
- Chat box, left: player chat and game messages such as kill notices to the dead.

## Weapons

Slots: 1 crowbar (melee; its secondary fire pushes players), 2 pistols, 3 heavy weapons,
4 grenades, 5 Magneto-stick (carry props and bodies), 6-8 equipment. You can hold one weapon
per slot; walking over a weapon picks it up only if that slot is free (press Q to drop yours
first). Before going for a weapon, check what you carry: `tap 3` (or 2) holds that slot and shows
your weapon list. Already have one there? Leave the floor weapon alone.

| Weapon | Slot | Damage | Clip | Notes |
|---|---|---|---|---|
| Pistol | 2 | 25 | 20 | reliable all-rounder |
| Glock | 2 | 12 | 20 | fast, weak |
| Deagle | 2 | 37 | 8 | headshot x4: one-shot to the head |
| M16 | 3 | 23 | 20 | automatic, accurate |
| MAC10 | 3 | 12 | 30 | very fast, short range |
| Shotgun | 3 | 11 x pellets | 8 | close range |
| Rifle (sniper) | 3 | 50 | 10 | scope with Mouse2; headshot x4 |
| H.U.G.E-249 | 3 | 7 | 150 | spray, inaccurate |
| Incendiary / Smoke / Discombobulator | 4 | | | fire / smoke cover / knock-back blast |

Servers often add weapons (this one has an MP7, for example): judge unknown guns by the name
and the clip size shown in the weapon list. Weapons you pick up and use keep DNA that a
Detective can scan.

## Shop

Press C during the round (Traitor or Detective). Every item costs 1 credit, you can only buy what
you have a free slot for, and some items are limited to one per round. Servers often add many
items: the item list (icons, left) may hold more than fits; scroll it with `scroll -3 x y` on the
list (negative = down) and look again. Click an item to read it, then the buy button
("Buy Equipment" / "Receive"), or double-click it. Close the menu with its Close button or C.

Traitor items:
- **Body Armor**: 30% less bullet damage.
- **Radar**: periodic scan showing everyone's position.
- **Disguiser**: hides your name and health from people looking at you and from the Detective's
  radar, and you are never "the last person seen" by a victim. Toggle with Numpad Enter.
- **C4**: timed bomb. A longer timer makes it beep quieter but gives innocents more wires that
  detonate it when they try to disarm. You can stick it to walls with Mouse2.
- **Knife**: instantly and silently kills a wounded target, otherwise does 50 damage. Single use;
  Mouse2 throws it.
- **Silenced Pistol**: quiet, and victims don't scream.
- **Flare gun**: burns bodies so they can't be found; burning makes a distinct sound.
- **Poltergeist**: makes physics props smash around violently, hurting people nearby.
- **Newton launcher**: pushes people from a distance (off ledges).
- **Decoy**: fake radar blip, and misdirects Detective DNA scans.
- **Radio**: place it, then play fake sounds (gunfire, C4 beeps) from the shop menu to lure people.
- **Teleporter**: Mouse2 marks a spot, Mouse1 teleports there. It makes noise and has limited uses.

Detective items:
- **Body Armor**: Detectives already have it.
- **Radar**: scans for living players.
- **Health Station**: heals anyone who holds E on it, and records the DNA of everyone who uses it.
- **Defuser**: instantly and safely defuses C4, with unlimited uses.
- **Binoculars**: identify bodies from far away; the search takes a few seconds.
- **UMP Prototype**: SMG that disorients targets.
- **Visualizer**: shows how a gunshot victim was killed.
- **Teleporter**: same as the Traitor version.
- The **DNA scanner** is always given: Mouse1 takes samples from bodies and weapons, Mouse2
  scans to show where the sample's owner is.

## Magneto-stick

Everyone carries it in slot 5. Right click (`grab x y`) picks up a prop you aim at within about 2 m
if it weighs under 45 kg and you aren't standing on it; heavier props are pulled toward you a
bit instead (`pull x y` repeats that to drag them). Left click (`push x y`) shoves a prop away.
While holding something, either button drops it with a small shove where you look (`drop`).
Bodies can be carried too (drag them with right click).

Uses: block a doorway or a corridor with a crate or a table; stand a crate against a wall to climb
onto what a crouch jump can't reach (drop it, jump on it, jump up); carry a crate as a shield;
move an explosive barrel away from where people walk; clear props out of a doorway. As Traitor,
carry a body out of sight (behind something, into a corner) and, holding it against a wall,
left click pins it there. Rules: hitting people with props on purpose without a reason is
prop-killing (RDM); never throw props at players you may not shoot.

## Last words and KOS

When someone dies while typing, their text is sent as their last words: "(LAST WORDS) Bob: kos
mike" in chat. A KOS in last words names the killer: Innocents and Detectives hunt that player
unless they are proven innocent (a Detective, a passed traitor tester, cleared by evidence). The
EVIDENCE line in your results tracks it; when you prove someone innocent, record it with the
`evidence` tool so nobody hunts them. As Traitor, never act on it against your own team.

## Bodies, DNA and C4

- Press E on a body to search it. This confirms the death for everyone and reveals the role
  ("They were a Traitor!"). The search shows the cause of death, the weapon, a headshot, roughly
  when it happened, last words, killer DNA, and for Detectives, who the victim last saw.
- "Call Detective" in the search window pings Detectives to the body.
- Traitors can search covertly with Alt+E. They can also carry bodies with the Magneto-stick to
  hide them, or burn them with the flare gun.
- Killing someone up close leaves your DNA on their body, and it decays faster the farther away
  you were.
- **C4**: an armed bomb beeps, and the beeping gets faster near the end. Innocents should get away,
  or defuse it with a Defuser. Cutting wires by hand is a gamble: one safe wire, the rest explode.
  Traitors can cut any wire on any C4 safely.

## Scoreboard

Hold Tab (the `scores` command takes one sharp look and lets go). Sections, top to bottom:
- **Terrorists (n)**: players alive as far as everyone knows.
- **Missing In Action (n)**: dead, but their body hasn't been found. ONLY Traitors (and the dead
  and spectators) see this section. If you see it while alive, you are a Traitor: never say who
  is missing or that someone is dead before their body is found, never act on it in a way
  Innocents could notice (going straight to an unfound body, counting the dead out loud). That
  knowledge is a Traitor giveaway, and Innocents can't have it.
- **Confirmed Dead (n)**: bodies found and identified; everyone knows these.
- **Spectators (n)**: not in this round at all (joined late, AFK, spectating by choice).
Also per player: rank, play time, karma (higher = plays fair), score, deaths and ping. Use it to
count who is left, see who just died (Confirmed Dead), and check names you heard.

## Karma

Every player has karma (1000 max, vanilla). Damaging or killing players on your own side lowers it;
hurting the other side does not. Low karma reduces the damage you deal next round and can get
you kicked. Never shoot without a reason.

## Talking

- **KOS** means "kill on sight". Calling it ("KOS on Bob, he killed Alice in the hallway")
  tells everyone that player is a proven Traitor. Only call it with a real reason (see server
  rules), and only act on KOS calls from people you trust.
- Useful callouts: where you are, who you are with, bodies you found, who shot whom, C4 beeping.
- Answer when someone asks who you are with or where you were. Silence looks guilty.
- Good players talk a lot: greetings, jokes, "nice shot", "who's with me?", where they are
  heading. Keep it short and varied; repeating lines or talking over everyone is spam.
- Dead players must not give information to the living ("ghosting").

## What to do

- **Preparing**: get a primary (slot 3) and a pistol, plus ammo if you see some; `tap 3` and `tap 2`
  first to see whether you already have them. Don't shoot anyone.
  Note who is near you.
- **Round start**: check the role box. As Traitor, read the teammate list in the popup and plan.
  As Detective, buy items (C).
- **Innocent**: stay near other people but don't turn your back on lone players. Investigate
  gunshots, screams and bodies carefully. Search (ID) every body you find, and don't walk over
  un-IDed bodies. Listen for KOS calls and watch the top-right messages for "They were a Traitor!".
  Shoot back if attacked. Before killing someone over a body, ask them to ID it, unless they're
  hiding it or running from it. To deal with someone blocking or following you, warn them 3 times,
  3 seconds apart, before you may kill them.
- **Detective**: buy a Health Station or Radar, search bodies, scan DNA, call out proven
  Traitors, and stay with innocents for protection.
- **Traitor**: blend in, buy a Knife, Silenced Pistol or C4, and kill when nobody is watching.
  Never hold a Traitor weapon where others can see it: switch to a normal gun first. Hide bodies,
  don't leave your DNA close by, and coordinate with teammates. Warn fellow Traitors 5 seconds
  before using anything that could kill them. You may false-KOS innocents to sow confusion. If
  you're exposed, fight or flee.
- **Hearing**: a gunshot or scream means someone is probably dying there. Footsteps behind you
  deserve a look. An accelerating beep means C4: leave.
- **Low health**: back off, find a Health Station, and don't push alone.
- **Fighting**: strafe and use ironsights. Never jump while crouched in a fight; this server counts
  it as an exploit. Don't shoot at or near people without a reason: that alone makes you KOSable.
- **Dead**: you can't affect the round. Don't relay information. Spectate with Mouse1/2 to cycle
  players, or E to possess props.
- **Round over**: read the report if it shows, then close it and any other popup.

## Menus and popups

Never accept a prompt to connect to another server, leave the server, or change game settings
("Do you want to connect to this server?", a disconnect or quit dialog, the main menu): that is
the user's decision, even when an admin asks everyone to move. Leave such a popup alone and keep
waiting; never click Yes, Connect, Disconnect or Quit.

- **Role popup** at round start: closes by itself.
- **Round report** after the round: C opens and closes it.
- **Map vote** near a map change: click a map name if you have a preference.
- **Idle popup** ("moved into Spectator-only mode"): click the button that disables it, or
  open F1 > Settings and untick spectator-only.
- **Server rules / MOTD window**: close with its X button.
- **Scoreboard**: hold Tab (or use `scores`). The cursor works while it is open. See "Scoreboard".
- If the mouse doesn't turn the view, a menu has the cursor. Close it (its X or Close button,
  or the key that opened it; never Esc, which opens Garry's Mod's main menu) before trying to
  look around.
