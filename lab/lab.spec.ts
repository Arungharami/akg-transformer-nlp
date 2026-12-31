import {test,expect} from '@playwright/test'
test('lab navigation, evidence and trace',async({page})=>{
 const errors:string[]=[]
 page.on('pageerror',e=>errors.push(e.message))
 await page.goto('/lab/decision-studio/',{waitUntil:'networkidle'})
 await page.getByRole('button',{name:'Dark',exact:true}).click()
 await expect(page.locator('main')).toHaveClass('dark')
 await page.getByRole('button',{name:'Next',exact:true}).click()
 await expect(page.locator('#studio article')).toContainText('Step 2')
 for(let i=0;i<10;i++){
   const b=page.locator('#labs button').nth(i)
   await b.focus()
   await page.keyboard.press('Enter')
   await expect(b).toHaveAttribute('aria-pressed','true')
   await expect(page.locator('#labs article')).toBeVisible()
   expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1)).toBe(true)
 }
 await page.getByLabel('Search evidence').fill('repeat30')
 await expect(page.locator('tbody tr')).toHaveCount(9)
 for(const name of ['CSV','JSON']){
  const download=page.waitForEvent('download')
  await page.getByRole('button',{name,exact:true}).click()
  expect((await download).suggestedFilename()).toBe('records.'+name.toLowerCase())
 }
 expect(errors).toEqual([])
})
