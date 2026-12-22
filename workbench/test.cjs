const test=require('node:test'),assert=require('node:assert/strict'),E=require('./engine.js');
test('CSV escapes quotes and formula cells',()=>{assert.equal(E.csv([['a"b','=2+2']]),'"a""b","\'=2+2"')});
test('ranked text search includes line references',()=>{assert.deepEqual(E.search('other\nred red\nred','red').map(x=>x.line),[2,3]);assert.deepEqual(E.search('text',''),[])});
test('weighted route selects shorter path',()=>{assert.deepEqual(E.route([['A','B',9],['A','C',2],['C','B',2]],'A','B'),{path:['A','C','B'],minutes:4});assert.equal(E.route([['A','B',9]],'A','C'),null)});
test('YAML subset validation and duplicate detection',()=>{assert.equal(E.parseStudents('students:\n- name: Sam\n  gpa: 3.8').rows[0].gpa,3.8);assert.equal(E.parseStudents('- name: Sam\n  gpa: 5').errors.length,1);assert.ok(E.parseStudents('- name: A\n  name: B\n  gpa: 3').errors.length)});
test('vowels preserve positions and sort case-sensitively',()=>{assert.equal(E.vowelSort('lEetcOde'),'lEOtcede');assert.equal(E.vowelSort('xyz'),'xyz')});
test('arithmetic division by zero rejected',()=>{assert.equal(E.calc('divide',1,0),null);assert.equal(E.calc('multiply',5,3),15)});
test('API creates, validates, updates, deletes',()=>{const db=[];assert.equal(E.api(db,'POST',0,{name:'test',price:2})[0],201);assert.equal(E.api(db,'POST',0,{name:'test',price:-1})[0],422);assert.equal(E.api(db,'PATCH',1,{name:'new',price:3})[0],200);assert.equal(E.api(db,'GET',1)[1].name,'new');assert.equal(E.api(db,'DELETE',1)[0],204);assert.equal(E.api(db,'GET',1)[0],404)});
