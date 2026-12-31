#!/usr/bin/env node
/** Run each current journey once. Named runs also accept the registered older names. */
import { execute, suite } from './flow.mjs';
const selected = process.argv.slice(2);
await execute(selected.length ? selected : suite);
