import {defineConfig} from '@playwright/test'
export default defineConfig({
 workers:1, retries:1, timeout:60000,
 webServer:{command:'python3 -m http.server 8040 --directory out',port:8040},
 use:{baseURL:'http://127.0.0.1:8040',acceptDownloads:true},
 projects:[{name:'phone',use:{browserName:'chromium',viewport:{width:390,height:844}}},
 {name:'tablet',use:{browserName:'webkit',viewport:{width:820,height:1080}}},
 {name:'desktop',use:{browserName:'firefox',viewport:{width:1450,height:920}}}]
})
