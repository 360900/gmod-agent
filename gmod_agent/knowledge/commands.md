# Commands

`act` takes commands separated by `;`. Body commands become **intents**: they keep running
after the call returns, side by side, each on the part of the body it needs (gaze, legs,
stance, trigger, hands, voice), until done, cancelled or replaced. `A > B > C` chains them:
each starts when the one before finished. Every command answers with its intent id (#7), and
every result has a DOING line (what each intent is doing, or why it waits) and a KNOWN line
(the players, bodies and things the brain knows, with ids).

A new intent of yours on the same body part replaces your older one (a new `move` replaces the
last `move`); intents on other parts keep going. Reflexes outrank you for a moment (being shot,
walking into lava) and your intents continue afterwards by themselves.

## Targets
- `p3`, `b2`, `x1`: an entity from the KNOWN line; a player's name works too (`Hofman`).
- `x y`: pixels of the last image (768 px wide, crosshair at the centre). A person there
  becomes a player entity; for `id`/`use` the point becomes a body/thing entity.
- `area B3`: a part of the map (the status line names the area you're in).
- `dir yaw [pitch]`: degrees from where you look now (+ right, + up).

## Body
    move <target> [near u]       go there on a planned route (around walls, lava, deadly drops;
                                 opens doors, jumps, climbs ladders, swims). `goto` = move
    go <place> | go <x> <y> [z]  the same to a marked place, an area or map coordinates (as
                                 `where` prints them)
    follow <target> [near u]     keep near a player (default ~3 m) until cancelled
    look <target> [once]         keep looking at it (a player is tracked as they move);
                                 `once` = turn there, then done. `aimat x y` = look x y once
    aim <yaw> [pitch]            turn by degrees (+ right, + up)
    crouch / stand               stance; stays until `stand`
    attack <target> [for ms] [every ms]   aim at a player and fire while that player (and only
                                 that player) is under the crosshair; holds fire otherwise
    fire [<target>] [for ms] [every ms]   pull the trigger (with a target: only while it's under
                                 the crosshair); `every 400` taps for semi-automatic guns
    shoot [ms] [every_ms]        fire at whatever is in front (things that aren't players)
    use <target>                 walk up to it and press E (doors, buttons, health stations)
    id <target>                  walk to a body, search it, and get the search window as an
                                 image (it is closed for you)
    cover                        get out of the last attacker's sight, the shortest way
    explore                      go to the nearest part of the map not visited lately
    walk <keys> [ms]             raw movement keys for up to 2 s (w a s d ctrl space joined with
                                 +); `walk w+space 1200` swims up and climbs out of water
    jump                         a crouch jump (a plain jump in a fight: server rule)
    say "text" [team]            talk in voice chat (solo only; team = Traitors only)
    cancel #id | <part> | <kind> | all   end intents: `cancel #5`, `cancel legs`, `cancel fire`
    stop                         end all your intents
    stopmove / stopshoot / stoptrack     end your legs / trigger / look intents
    wait <ms>                    in a chain: wait before the next step (alone: a pause)

## Raw input (runs at once, in order)
    tap <key>                    e, r, q, f1, ...; `tap 1`-`tap 9` hold that weapon slot and
                                 return the weapon list (shows everything you carry)
    hold <keys> <ms> | down <keys> | up <keys|all>
    click [x y] | rclick [x y] | hover x y      menus and popups (never Esc)
    scroll <n> <x> <y>           mouse wheel over a menu list at that pixel (n<0 down): more shop
                                 items. Never outside menus: there the wheel triggers binds
    level | snap (also return a frame from now) | scores (the scoreboard)
    sweep [n]                    look all around and back (a Traitor's witness check only)
    roam [on|off]                keep walking and looking around on your own at idle priority

## Map
    where                        the map, your area and position, and the places you marked
    map [metres]                 a picture of the map from above: you (arrow), areas (labels for
                                 `move area C4`), lava, ladders, the players and things you know
    mark <name>                  save where you stand as a named place (kept for this map); it
                                 becomes an entity you can `move` to
    ladder                       climb the nearest ladder to its other end

## Magneto-stick (slot 5)
    grab [x y] | drop | push [x y] | pull [x y]   pick up a prop (within ~2 m, under 45 kg),
                                 let go, shove it away, drag a heavy one. Stand a crate against a
                                 wall to climb what a jump can't reach; never throw props at people

## Examples
    move 512 300; look p3                 walk there while watching p3
    crouch; id b2 > attack p4             crouched: search the body, then fight p4
    follow p3; say "right behind you"     (solo) follow and talk at once
    attack p5 for 3000 every 400          a semi-automatic pistol at p5
    cancel #12                            stop just that one
