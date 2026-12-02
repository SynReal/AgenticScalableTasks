import path from 'node:path';
import {catalogPath,worker,data,read} from './config.mjs';
await worker(['catalog',catalogPath],path.join(data,'catalog.log'));
const c=read(catalogPath);
console.log(c.tasks.length+' installed classes, '+c.components.layouts.length+' layouts, '+c.components.styles.length+' styles, '+c.objects.length+' local model files');
